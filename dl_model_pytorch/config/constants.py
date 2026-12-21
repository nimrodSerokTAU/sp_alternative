"""Column names and dataset-level constants shared across the package."""

CODE_COL = "code"        # one alternative MSA (row id)
GROUP_COL = "code1"      # the dataset / MSA group that alternatives belong to
ALIGNER_COL = "aligner"  # derived in preprocessing
TAXA_COL = "taxa_num"

# All possible label columns. They are never used as features.
LABEL_COLS = ("ssp_from_true", "dseq_from_true", "dpos_from_true", "RF_phangorn_norm", "class_label")

# Identifier columns. They are never used as features.
ID_COLS = (CODE_COL, GROUP_COL, ALIGNER_COL)

PREDICTED_SCORE_COL = "predicted_score"

# Default sum-of-pairs score column used as the baseline in pick-best analysis.
SOP_SCORE_PROTEIN = "sp_BLOSUM62_GO_-10_GE_-0.5"
SOP_SCORE_NUCLEOTIDE = "sp_NucleotidesPAM250_GO_-1.5_GE_0"

# Preset feature list (the old "mode 3").
FEATURES_PRESET_SMALL = [
    "sp_mismatch_norm_PAM250", "sp_mismatch_norm_BLOSUM62",
    "sp_norm_PAM250_GO_-6_GE_-0.2", "sp_PAM250_GO_-6_GE_-0.2",
    "constant_sites_pct", "sp_match_count", "sp_match_count_norm",
    "sp_mismatch_count", "sp_mismatch_count_norm",
    "msa_length", "taxa_num",
    "entropy_sum", "entropy_mean", "entropy_75_pct",
    "sp_go_norm", "sp_ge_norm",
    "parsimony_sum", "parsimony_mean", "parsimony_25_pct", "parsimony_75_pct", "parsimony_max",
    "k_mer_average_K5", "k_mer_90_pct_K5", "single_char_count",
    "num_cols_no_gaps", "num_cols_2_gaps", "gaps_len_four_plus",
    "gaps_all_except_1_len4plus", "gaps_2seq_len1",
    "num_cols_all_gaps_except1", "av_gap_segment_length", "num_unique_gaps",
    "bl_mean", "bl_max", "bl_25_pct", "n_unique_sites",
]
FEATURE_PRESETS = {"small": FEATURES_PRESET_SMALL}

# Codes of the default (non-alternative) MSA produced by each aligner.
# Used by pick-best and subsampling. Values are regexes matched against `code`.
DEFAULT_ALIGNER_PATTERNS = {
    "mafft": r"^MSA\.MAFFT\.aln\.With_Names$",
    "prank": r"^MSA\.PRANK\.aln\.(?:With_Names|best\.fas)$",
    "muscle": r"^MSA\.MUSCLE\.aln\.best\.\w+\.fas$",
    "baliphy": r"^MSA\.BALIPHY\.aln\.best\.\w+\.fas$",
}
