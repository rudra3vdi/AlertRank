import os
import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder

from geo_utils import lookup_coords, haversine_km_vec

MODELS_DIR = "models"
HISTORY_ROWS_PER_ENTITY = 500


# -------------------------------------------------------------------------
# BEHAVIORAL PROFILER & FEATURE ENGINEER
# -------------------------------------------------------------------------
class ProfilerPipeline:
    """
    Learns per-entity "normal" behaviour and turns raw access logs into
    sequence-aware features.

    Sequential features (all backward-looking, so no future leakage):
      - time_since_last_event_min : gap since this entity's previous event
      - geo_velocity_kmph         : distance / time vs the entity's last known
                                    location (the core impossible-travel signal)
      - is_new_device_fingerprint : has this entity used this exact device
                                    fingerprint before
      - distinct_resources_5ev    : distinct resources in the entity's trailing
                                    5 events (lateral movement / insider drift)
      - failed_logins_15min       : failed logins for this entity in the
                                    trailing 15 minutes (brute force)
      - failed_logins_by_ip_15min : failed logins from this source IP in the
                                    trailing 15 minutes (credential stuffing)

    Baselines: one IsolationForest per entity with enough history, plus a
    global IsolationForest used as a fallback for cold-start entities.
    """

    def __init__(self):
        self.encoders = {}
        self.entity_models = {}
        self.global_model = IsolationForest(n_estimators=100, contamination=0.02, random_state=42)
        self.cat_cols = ['entity_type', 'source_ip', 'geo_location', 'resource_accessed',
                         'auth_method', 'command_sequence', 'device_fingerprint']
        self.seq_feature_cols = [
            'time_since_last_event_min', 'geo_velocity_kmph', 'is_new_device_fingerprint',
            'distinct_resources_5ev', 'failed_logins_15min', 'failed_logins_by_ip_15min'
        ]
        # entity_id -> set of device fingerprints known to be legitimate for it.
        self.entity_known_fingerprints = {}
        # entity_id -> raw (un-encoded) recent history, used both as look-back
        # context at inference time and for re-fitting a profile later.
        self.entity_history = {}

        os.makedirs(MODELS_DIR, exist_ok=True)

    @property
    def model_features(self):
        return self.cat_cols + ['session_duration', 'hour', 'day_of_week'] + self.seq_feature_cols

    # ------------------------------------------------------------------
    # TIME FEATURES
    # ------------------------------------------------------------------
    def extract_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extracts hour and day of week to capture temporal behavioral habits."""
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        return df

    # ------------------------------------------------------------------
    # SEQUENTIAL / BEHAVIOURAL FEATURE ENGINEERING
    # ------------------------------------------------------------------
    def _history_context(self, df: pd.DataFrame) -> pd.DataFrame:
        """Last known event of each entity in `df`, taken from stored history,
        so the first streamed event of an entity is compared against what it
        did before (instead of looking like it has no history at all)."""
        frames = []
        for e_id in df['entity_id'].unique():
            hist = self.entity_history.get(e_id)
            if hist is not None and len(hist):
                frames.append(hist.tail(1))
        if not frames:
            return pd.DataFrame(columns=df.columns)
        ctx = pd.concat(frames, ignore_index=True)
        ctx = ctx[[c for c in df.columns if c in ctx.columns]]
        ctx['timestamp'] = pd.to_datetime(ctx['timestamp'])
        # never let context rows sit *after* the events they give context to
        first_seen = df.groupby('entity_id')['timestamp'].min()
        ctx = ctx[ctx['timestamp'] <= ctx['entity_id'].map(first_seen)]
        return ctx

    def engineer_sequential_features(self, df: pd.DataFrame, is_training: bool,
                                     use_history_context: bool = True) -> pd.DataFrame:
        """Adds backward-looking, per-entity / per-IP sequential features.
        Returns a frame with the same index and row order as `df`.

        At inference time (is_training=False) this does NOT modify the
        profiler's learned state, so calling it repeatedly on the same data
        always gives the same result."""
        df = df.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        original_index = df.index
        df = df.reset_index(drop=True)
        df['_orig_order'] = np.arange(len(df))
        df['_is_ctx'] = False

        if not is_training and use_history_context and self.entity_history:
            ctx = self._history_context(df)
            if len(ctx):
                ctx['_orig_order'] = -1
                ctx['_is_ctx'] = True
                df = pd.concat([ctx, df], ignore_index=True)

        # sort by entity, then time (context rows first on ties)
        by_entity = df.sort_values(['entity_id', 'timestamp', '_orig_order'], kind='stable').copy()

        # time since this entity's previous event (minutes); first-ever
        # event gets a large sentinel meaning "no recent history".
        prev_time = by_entity.groupby('entity_id')['timestamp'].shift(1)
        gap_min = (by_entity['timestamp'] - prev_time).dt.total_seconds() / 60.0
        by_entity['time_since_last_event_min'] = gap_min.fillna(99999.0)

        # geo-velocity: distance to previous event's location / time elapsed.
        coords = by_entity['geo_location'].map(lookup_coords)
        lat = coords.map(lambda c: c[0] if c is not None else np.nan)
        lon = coords.map(lambda c: c[1] if c is not None else np.nan)
        prev_lat = lat.groupby(by_entity['entity_id']).shift(1)
        prev_lon = lon.groupby(by_entity['entity_id']).shift(1)
        dist_km = haversine_km_vec(prev_lat.values, prev_lon.values, lat.values, lon.values)
        dt_hours = (gap_min / 60.0).clip(lower=1.0 / 60.0)  # floor at 1 minute
        velocity = pd.Series(dist_km / dt_hours.values, index=by_entity.index)
        velocity[prev_time.isna()] = 0.0   # no prior event -> no velocity signal
        velocity[velocity.isna()] = -1.0   # geo unresolvable (e.g. "Unknown, Unknown")
        by_entity['geo_velocity_kmph'] = velocity

        # is this device fingerprint new for this entity (chronologically)?
        seen = {} if is_training else {k: set(v) for k, v in self.entity_known_fingerprints.items()}
        is_new_flags = np.empty(len(by_entity), dtype=int)
        for i, (e_id, fp) in enumerate(zip(by_entity['entity_id'].values, by_entity['device_fingerprint'].values)):
            bucket = seen.setdefault(e_id, set())
            is_new_flags[i] = 0 if fp in bucket else 1
            bucket.add(fp)
        by_entity['is_new_device_fingerprint'] = is_new_flags
        if is_training:
            self.entity_known_fingerprints = seen

        # rolling distinct-resource count over the trailing 5 events per entity
        def _rolling_distinct(values, window=5):
            out = np.empty(len(values), dtype=int)
            for i in range(len(values)):
                out[i] = len(set(values[max(0, i - window + 1): i + 1]))
            return out

        by_entity['distinct_resources_5ev'] = (
            by_entity.groupby('entity_id')['resource_accessed']
            .transform(lambda s: _rolling_distinct(s.tolist()))
        )

        # rolling failed-login counts (15 min), by entity and by source_ip.
        # Explicit two-pointer sliding window per group, so behaviour does not
        # depend on the pandas version.
        by_entity['_is_failed'] = (by_entity['command_sequence'] == 'login_failed').astype(int)

        def _sliding_window_count(frame: pd.DataFrame, group_col: str, window_minutes: int = 15) -> pd.Series:
            out = pd.Series(0.0, index=frame.index)
            window = np.timedelta64(window_minutes, 'm')
            for _, group in frame.sort_values([group_col, 'timestamp'], kind='stable').groupby(group_col):
                ts = group['timestamp'].values
                flags = group['_is_failed'].values
                counts = np.empty(len(ts))
                left = 0
                running = 0
                for right in range(len(ts)):
                    running += flags[right]
                    while ts[right] - ts[left] > window:
                        running -= flags[left]
                        left += 1
                    counts[right] = running
                out.loc[group.index] = counts
            return out

        by_entity['failed_logins_15min'] = _sliding_window_count(by_entity, 'entity_id')
        by_entity['failed_logins_by_ip_15min'] = _sliding_window_count(by_entity, 'source_ip')

        # drop context rows and restore the caller's original order + index
        result = by_entity[~by_entity['_is_ctx']].sort_values('_orig_order')
        result = result.drop(columns=['_is_failed', '_orig_order', '_is_ctx'])
        result.index = original_index
        return result

    # ------------------------------------------------------------------
    # CATEGORICAL ENCODING
    # ------------------------------------------------------------------
    def _encode(self, df_processed: pd.DataFrame) -> pd.DataFrame:
        for col in self.cat_cols:
            le = self.encoders[col]
            known_classes = set(le.classes_)
            df_processed[col] = df_processed[col].astype(str).apply(
                lambda x: x if x in known_classes else '<UNKNOWN>'
            )
            df_processed[col] = le.transform(df_processed[col])
        return df_processed

    def fit_transform_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fits label encoders and transforms features (training time)."""
        df_processed = self.engineer_sequential_features(df, is_training=True)
        df_processed = self.extract_time_features(df_processed)

        for col in self.cat_cols:
            le = LabelEncoder()
            le.fit(list(df_processed[col].astype(str).unique()) + ['<UNKNOWN>'])
            self.encoders[col] = le
        df_processed = self._encode(df_processed)

        # raw per-entity history buffer (most recent rows per entity)
        df_sorted = df.assign(timestamp=pd.to_datetime(df['timestamp'])).sort_values('timestamp', kind='stable')
        self.entity_history = {
            e_id: grp.tail(HISTORY_ROWS_PER_ENTITY).copy()
            for e_id, grp in df_sorted.groupby('entity_id')
        }

        joblib.dump(self.encoders, os.path.join(MODELS_DIR, 'encoders.pkl'))
        joblib.dump(self.entity_known_fingerprints, os.path.join(MODELS_DIR, 'entity_known_fingerprints.pkl'))
        joblib.dump(self.entity_history, os.path.join(MODELS_DIR, 'entity_history.pkl'))
        return df_processed

    def transform_features(self, df: pd.DataFrame, use_history_context: bool = True) -> pd.DataFrame:
        """Transforms features for inference, handling unseen categories."""
        df_processed = self.engineer_sequential_features(
            df, is_training=False, use_history_context=use_history_context)
        df_processed = self.extract_time_features(df_processed)
        return self._encode(df_processed)

    # ------------------------------------------------------------------
    # BASELINE PROFILES (per-entity + global fallback for cold-start)
    # ------------------------------------------------------------------
    def build_profiles(self, df: pd.DataFrame) -> pd.DataFrame:
        """Builds per-entity baseline models and a global fallback (cold-start).
        Returns the processed training features so they can be reused."""
        print("Building behavioral profiles...")

        df_processed = self.fit_transform_features(df)
        features = self.model_features

        self.global_model.fit(df_processed[features])
        joblib.dump(self.global_model, os.path.join(MODELS_DIR, 'global_profiler.pkl'))

        self.entity_models = {}
        for e_id, group in df_processed.groupby('entity_id'):
            if len(group) > 10:
                clf = IsolationForest(n_estimators=50, contamination=0.01, random_state=42)
                clf.fit(group[features])
                self.entity_models[e_id] = clf

        joblib.dump(self.entity_models, os.path.join(MODELS_DIR, 'entity_profiles.pkl'))
        print(f"Successfully built profiles for {len(self.entity_models)} entities.")
        return df_processed

    def update_profile(self, entity_id: str, approved_events: pd.DataFrame = None) -> bool:
        """Concept-drift handling: an analyst has marked `approved_events`
        (raw rows) as legitimate. They are added to the entity's history, their
        device fingerprints become known-good, and the entity's baseline is
        re-fitted so the same new behaviour stops being re-flagged.

        Returns True if the profile was re-fitted, False if there wasn't
        enough history to do so."""
        history = self.entity_history.get(entity_id)
        frames = [f for f in (history, approved_events) if f is not None and len(f)]
        if not frames:
            return False

        history = pd.concat(frames, ignore_index=True)
        history['timestamp'] = pd.to_datetime(history['timestamp'])
        history = (history.drop_duplicates(subset=['timestamp', 'source_ip', 'resource_accessed', 'device_fingerprint'])
                          .sort_values('timestamp', kind='stable')
                          .tail(HISTORY_ROWS_PER_ENTITY)
                          .reset_index(drop=True))
        self.entity_history[entity_id] = history

        if approved_events is not None and len(approved_events):
            self.entity_known_fingerprints.setdefault(entity_id, set()).update(
                approved_events['device_fingerprint'].astype(str))

        joblib.dump(self.entity_history, os.path.join(MODELS_DIR, 'entity_history.pkl'))
        joblib.dump(self.entity_known_fingerprints, os.path.join(MODELS_DIR, 'entity_known_fingerprints.pkl'))

        if len(history) <= 10:
            return False

        processed = self.transform_features(history, use_history_context=False)
        clf = IsolationForest(n_estimators=50, contamination=0.01, random_state=42)
        clf.fit(processed[self.model_features])
        self.entity_models[entity_id] = clf
        joblib.dump(self.entity_models, os.path.join(MODELS_DIR, 'entity_profiles.pkl'))
        return True

    # ------------------------------------------------------------------
    # SCORING
    # ------------------------------------------------------------------
    def score_processed(self, df_processed: pd.DataFrame) -> np.ndarray:
        """Baseline anomaly score (higher = more anomalous) for already
        processed features: per-entity model where one exists, global model
        otherwise (cold-start)."""
        features = self.model_features
        scores = pd.Series(-self.global_model.score_samples(df_processed[features]),
                           index=df_processed.index, dtype=float)

        for e_id, group in df_processed.groupby('entity_id'):
            model = self.entity_models.get(e_id)
            if model is not None:
                scores.loc[group.index] = -model.score_samples(group[features])

        return scores.values

    def compute_anomaly_scores(self, df: pd.DataFrame) -> np.ndarray:
        """Convenience wrapper: process raw logs, then score them."""
        return self.score_processed(self.transform_features(df))
