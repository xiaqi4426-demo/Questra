"""Shared data contract v1.0 constants."""

CONTRACT_VERSION = "1.0"
BASE_MODEL_REPO_ID = "Qwen/Qwen3-1.7B-Base"
BASE_MODEL_HF_REVISION = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
PLAIN_TOKEN_ID_MIN = 0
PLAIN_TOKEN_ID_MAX = 151642
PLAIN_VOCAB_SIZE = 151643
V_DOC_SIZE = 151669
V_SELF_SIZE = 151644
CONTROL_TOKEN_IDS = {"endoftext": 151643, "to_self": 151669, "to_world": 151670}
WORLD_WINDOW_MAX_TOKENS = 8192
WORLD_WINDOW_MAX_TOKENS_DOC_END = 8191
DOCUMENT_SPLITS = ("train_cold_start", "train_autonomous", "val_dev", "val_confirm")
TRAIN_SPLITS = ("train_cold_start", "train_autonomous")
EVAL_SPLITS = ("val_dev", "val_confirm")
PRIMARY_BUCKETS = {
    0: "code_engineering", 1: "math_logic", 2: "science_tech",
    3: "humanities_narrative", 4: "cultivation",
}
CULTIVATION_SUB_BUCKETS = ("5a_story", "5b_essay", "5b_external", "5b_workdoc", "core_letter")
PROBE_TYPES = ("code_completion", "logic_derivation", "natural_continuation")
SNAPSHOT_STATUSES = ("metadata_locked", "snapshot_verified")
NATURAL_FINISH_REASONS = ("stop", "end_turn")
SEG_RULE_VERSION = "v1.0-pilot"
ID_RULE_VERSION = "v1.0"
R2_PREFIX_STAGING = "staging"
R2_PREFIX_ARTIFACTS_BASE = "artifacts/base"
R2_PREFIX_ARTIFACTS_TOKENIZERS = "artifacts/tokenizers"
R2_PREFIX_RELEASES = "releases"
