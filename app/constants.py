# Gemini models
GEMINI_EMBEDDING_MODEL = "models/gemini-embedding-001"
GEMINI_CHAT_MODEL = "gemini-2.5-flash"
EMBEDDING_DIMENSIONS = 1536

# Embedding task types
TASK_TYPE_DOCUMENT = "RETRIEVAL_DOCUMENT"
TASK_TYPE_QUERY = "RETRIEVAL_QUERY"

# Retrieval
DEFAULT_MATCH_THRESHOLD = 0.72
DEFAULT_MATCH_COUNT = 3
MAX_EMBED_BATCH_SIZE = 20

# Answer quality
MAX_ANSWER_SENTENCES = 4

# Guideline types
GUIDELINE_TYPE_EM = "em_coding"
GUIDELINE_TYPE_JAWDA = "jawda"
GUIDELINE_TYPE_HAAD = "haad"
GUIDELINE_TYPE_DENIAL = "denial"

# Priority weights
WEIGHT_AMA_2021 = 10.0
WEIGHT_JAWDA = 5.0
WEIGHT_HAAD = 3.0
WEIGHT_DEFAULT = 1.0

# CPT codes governed by AMA 2021
AMA_2021_CPT_CODES = ["99202", "99203", "99204", "99205", "99211", "99212", "99213", "99214", "99215"]

# Document source names
SOURCE_AMA_2021 = "AMA 2021 E/M Office Outpatient"
SOURCE_CMS_1997 = "1997 CMS E/M Documentation Guidelines"
SOURCE_JAWDA_CODING = "Clinical Coding Process Review (JAWDA)"
SOURCE_JAWDA_CERT = "JAWDA Data Certification 2026 Part IX"
SOURCE_HAAD = "HAAD Coding Manual (Abu Dhabi)"

# Fallback response
NOT_ENOUGH_INFO_RESPONSE = (
    "The provided clinical guidelines do not contain sufficient information "
    "to answer this question. Please consult the relevant guideline directly."
)
