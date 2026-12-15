import os
import re
import string
import ast
import math
import json
import nltk
import time
import pathlib
import torch

# Load spaCy model at module level (after other imports)
try:
	import spacy
	spacy_model_id = "en_core_web_trf" #"en_core_web_md"
	nlp_spacy = spacy.load(spacy_model_id)
except Exception as e:
	print(e)
	print(f"[WARNING] spaCy model {spacy_model_id} not found. Run: python -m spacy download {spacy_model_id}")
	nlp_spacy = None

import pandas as pd
from collections import Counter, defaultdict
from typing import List, Optional, Set, Any, Dict, Tuple

# Install: pip install lingua-language-detector
from lingua import Language, LanguageDetectorBuilder, IsoCode639_1

import warnings
warnings.filterwarnings('ignore')

MISC_DIR = os.path.dirname(os.path.abspath(__file__))

def get_cache_directory() -> pathlib.Path:
	user = os.getenv('USER')
	# Local laptop
	if user == "farid":
		return pathlib.Path("/home/farid/datasets/models")

	# HPC systems: distinguish by project ID / hostname
	hostname = os.environ.get("HOSTNAME", "")
	if "lumi" in hostname.lower() or pathlib.Path("/scratch/project_462001213").exists():
		return pathlib.Path("/scratch/project_462001213/models")
	if "roihu" in hostname.lower() or pathlib.Path("/scratch/project_2004072").exists():
		return pathlib.Path("/scratch/project_2004072/models")
	
	# Virtual Linux machine
	if user == "ubuntu":
		return pathlib.Path("/media/volume/models")
	
	raise RuntimeError(
		"Unable to determine cache directory. "
		"Set IMACCESS_CACHE_DIR explicitly."
	)

cache_directory = get_cache_directory()

nltk_modules = [
	'punkt',
	'punkt_tab',
	'wordnet',
	'averaged_perceptron_tagger',
	'averaged_perceptron_tagger_eng',
	'omw-1.4',
	'universal_tagset',
	'tagsets_json',
	'stopwords',
]
lemmatizer = nltk.stem.WordNetLemmatizer()

# check if nltk_data exists:
try:
	nltk.data.find('tokenizers/punkt')
except LookupError:
	print("Downloading NLTK data...")
	# Download only the required components
	nltk.download(
		nltk_modules,
		quiet=False,
		raise_on_error=True,
	)
# STOPWORDS = set(nltk.corpus.stopwords.words(nltk.corpus.stopwords.fileids())) # all languages
STOPWORDS = set(nltk.corpus.stopwords.words('english')) # english only
# Load custom stopwords from file
meaningless_words_path = os.path.join(MISC_DIR, 'meaningless_words.txt')
with open(meaningless_words_path, 'r') as file_:
	MEANINGLESS_PHRASES = set(
		[	
			line.strip().lower() 
			for line in file_
			if line.strip()
		]	
	)
STOPWORDS.update(MEANINGLESS_PHRASES)
HISTORICAL_ENGLISH_LANGUAGE_VOCABULARY = set()

geographic_references_path = os.path.join(MISC_DIR, 'geographic_references.txt')
with open(geographic_references_path, 'r') as file_:
	GEOGRAPHIC_REFERENCES = set(
		[
			line.strip().lower()
			for line in file_ 
			if line.strip()
		]
	)
# STOPWORDS.update(GEOGRAPHIC_REFERENCES)

# 2-letter postal codes for US states + DC
US_STATE_CODES = {
	'al', 'ak', 'az', 'ar', 'ca', 'co', 'ct', 'de', 'fl', 'ga',
	'hi', 'id', 'il', 'in', 'ia', 'ks', 'ky', 'la', 'me', 'md',
	'ma', 'mi', 'mn', 'ms', 'mo', 'mt', 'ne', 'nv', 'nh', 'nj',
	'nm', 'ny', 'nc', 'nd', 'oh', 'ok', 'or', 'pa', 'ri', 'sc',
	'sd', 'tn', 'tx', 'ut', 'vt', 'va', 'wa', 'wv', 'wi', 'wy',
	'dc'
}

# This DRASTICALLY improves accuracy on short text.
languages_to_check = [
	IsoCode639_1.EN, # English
	IsoCode639_1.DE, # German
	IsoCode639_1.FR, # French
	IsoCode639_1.ES, # Spanish
	IsoCode639_1.IT, # Italian
	IsoCode639_1.NL, # Dutch
	IsoCode639_1.PT, # Portuguese
	IsoCode639_1.SV, # Swedish
	IsoCode639_1.FI, # Finnish
	IsoCode639_1.DA, # Danish
	IsoCode639_1.NB, # Norwegian Bokmål
	IsoCode639_1.NN, # Norwegian Nynorsk
	IsoCode639_1.PL, # Polish
	IsoCode639_1.RU, # Russian
	IsoCode639_1.HU, # Hungarian
	IsoCode639_1.CS, # Czech
	IsoCode639_1.SK, # Slovak
	IsoCode639_1.EL, # Greek
	IsoCode639_1.BG, # Bulgarian
	IsoCode639_1.RO, # Romanian
]

# Preload the shortlisted detector
detector_shortlist = (
	LanguageDetectorBuilder
	.from_iso_codes_639_1(*languages_to_check)
	.with_preloaded_language_models()
	.build()
)

# Preload the full detector (all languages)
detector_all = (
	LanguageDetectorBuilder
	.from_all_languages()
	.with_preloaded_language_models()
	.build()
)

# Module-level in-memory cache
_SPACY_CACHE: Dict[str, Any] = {}
_CACHE_DIRTY = False  # Tracks if new entities were added to avoid unnecessary disk writes

from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import logging as transformers_logging
transformers_logging.set_verbosity_error()  # Only show errors, not warnings/info

language_model_ckpt = "papluca/xlm-roberta-base-language-detection"
language_model_kwargs: Dict[str, Any] = {
	"low_cpu_mem_usage": True,
	"trust_remote_code": True,
	"cache_dir": cache_directory,
	"dtype": torch.bfloat16,
}
language_model_tokenizer = AutoTokenizer.from_pretrained(
	language_model_ckpt,
	use_fast=True,
	trust_remote_code=True,
	cache_dir=cache_directory,
)
if language_model_tokenizer.pad_token is None:
	language_model_tokenizer.pad_token = tokenizer.eos_token
	language_model_tokenizer.pad_token_id = tokenizer.eos_token_id

if hasattr(language_model_tokenizer, "padding_side") and language_model_tokenizer.padding_side is not None:
	language_model_tokenizer.padding_side = "left"

language_detection_model = AutoModelForSequenceClassification.from_pretrained(
	language_model_ckpt,
	**language_model_kwargs
)
language_detection_model.eval()
id2lang = language_detection_model.config.id2label

def roberta_is_english(
	text: str,
	confidence_threshold: float,
	min_chars: int = 20,
	verbose: bool = False,
) -> bool:
	if not text or len(str(text).strip()) < min_chars:
		if verbose: 
			print(f"[SKIPPED] Text is too short or empty: {text} (min_chars={min_chars})")
		return False

	inputs = language_model_tokenizer(
		text,
		padding=True,
		truncation=True,
		max_length=512,
		return_tensors="pt",
	)
	
	with torch.no_grad():
		logits = language_detection_model(**inputs).logits
		probs = torch.softmax(logits, dim=-1)[0]
	
	# Get top prediction
	top_prob, top_idx = torch.max(probs, dim=0)
	top_lang = id2lang[top_idx.item()]
	en_prob = probs[[i for i, lang in id2lang.items() if lang == "en"][0]].item()
	decision = (top_lang == "en") and (top_prob.item() >= confidence_threshold)
	
	if verbose:
		print(text)
		print(f"Top Language: {top_lang} {top_prob.item():.4f} | eng_prob: {en_prob:.8f} (English? {decision})")
		print("-"*100)
	
	return decision

def is_english(
	text: str,
	confidence_threshold: float = 0.5,
	stopword_ratio_threshold: float = 0.35,
	use_shortlist: bool = True,
	verbose: bool = False,
) -> bool:
	if not text or not str(text).strip():
		return False

	pattern = r'\b[a-zA-Z]+(?:\.[a-zA-Z]+)*\.?\b'
	words = re.findall(pattern, text.lower())

	if not words:
		return False

	# # Filter out single-character tokens (initials, stray letters)
	words = [w for w in words if len(w.rstrip('.')) > 1]

	if verbose:
		print(f"\n{text}")
		print(f"Found {len(words)} words:\n{words}")

	# PHASE 0: Domain-specific English vocabulary check
	# Military/technical terms that are predominantly English in
	# your WW1/WW2 archive context, even if they have cognates
	# in other languages.
	DOMAIN_ENGLISH_WORDS = {
		# Military ranks & roles
		"admiral", "captain", "colonel", "sergeant", "lieutenant",
		"general", "major", "private", "corporal", "commander",
		"president", "minister", "officer", "ambassador", "diplomat",
		"commandant", "chiefs", "chief", "course",
		# Military units & concepts
		"military", "marching", "association", "prisoner", "prisoners",
		"infantry", "battalion", "regiment", "division", "brigade",
		"squadron", "personnel", "troops", "soldiers", "soldier",
		"hospital", "clinic", "medical", "medicine", "doctor",
		"cultural", "festival", "culture", "explosion",
		# Military equipment
		"howitzer", "panzer", "missile", "missiles", "airplane", "aeroplane",
		"submarine", "locomotive", "tank", "tanks", "cannon",
		"explosion", "grenade", "aircraft", "bomber", "fighter",
		"helicopter", "airfield", "runway", "cockpit", "propeller",
		"shelter", "car", "vehicle", "sailboat",
		# Naval
		"navy", "fleet", "cruiser", "destroyer", "battleship",
		"carrier", "torpedo", "warship", "frigate", "maritime",
		"ship", "shipyard",
		# Infrastructure
		"reservoir", "dam", "power", "station", "railway",
		"bridge", "tunnel", "harbor", "lighthouse", "barracks",
		"power", "plant", "powerplant",
		# Descriptive
		"museum", "monument", "statue", "massacre", 
		"interior", "exterior", "construction", "transport",
		"aerial", "panorama", "view", "entrance", "wreck",
		"wreckage", "camouflage", "formation", "prototype",
		"spring", "summer", "autumn", "winter", 
		"morning", "afternoon", "evening",
		"man", "men", "woman", "women",
		"portrait", "landscape", "seascape",
		"young", "old",
	}
	DOMAIN_ENGLISH_WORDS.update(GEOGRAPHIC_REFERENCES)
	DOMAIN_ENGLISH_WORDS.update(STOPWORDS)
	# Check if the text contains domain-specific English words
	domain_word_count = sum(
		1 
		for w in list(set(words))
		if w in DOMAIN_ENGLISH_WORDS
	)
	possibly_english: bool = False
	if domain_word_count > 0:
		# more than half is in our vocab => possibly English
		domin_english_ratio = domain_word_count / len(words) 
		if domin_english_ratio >= 0.50:
			possibly_english = True

	# PHASE 1: Stopword DENSITY check
	stopword_count = sum(1 for w in words if w in STOPWORDS)
	stopword_ratio = stopword_count / len(words) if len(words) > 0 else 0.0

	if stopword_ratio >= stopword_ratio_threshold:
		if verbose:
			print(f"[ENGLISH by STOPWORD DENSITY] ratio {stopword_ratio:.3f} >= {stopword_ratio_threshold}")
			print("-" * 100)
		return True

	# PHASE 2: English structural patterns (regex)
	# Common English caption structures that indicate English
	# regardless of proper nouns or technical terms.
	ENGLISH_PATTERNS = [
		r'\b(?:of|in|on|at|from|with|by|for|to|the|a|an)\b.*\b(?:of|in|on|at|from|with|by|for|to|the|a|an)\b',
		r'\b(?:air\s+base|naval\s+air|power\s+station|train\s+station)\b',
		r'\b(?:aircraft|airplane|aeroplane)\b',
		r'\b(?:world\s+war|ww\s*[12])\b',
		r'\b(?:photographer|photo|photograph|image|picture)\b',
		r'\b(?:model|serial|prototype|variant|version)\b',
		r'\b(?:squadron|division|regiment|battalion|corps)\b',
	]
	text_lower = text.lower()
	pattern_matches = sum(1 for p in ENGLISH_PATTERNS if re.search(p, text_lower))
	if pattern_matches >= 1 and len(words) >= 3:
		if verbose:
			print(f"[ENGLISH by STRUCTURAL PATTERN] {pattern_matches} pattern(s) matched")
			print("-" * 100)
		return True

	# PHASE 3: Lingua ML fallback
	detector = detector_shortlist if use_shortlist else detector_all
	cleaned_text = " ".join(str(text).split())
	results = detector.compute_language_confidence_values(cleaned_text)
	top_language = results[0].language
	top_score = results[0].value
	
	if top_language == Language.ENGLISH:
		if verbose:
			print(f"[ENGLISH by LINGUA] {top_language}")
			print("-" * 100)
		return True

	# PHASE 4: xlm-roberta-base-language-detection
	if roberta_is_english(text=text, confidence_threshold=confidence_threshold, verbose=False):
		if verbose:
			print(f"[ENGLISH by XLM-RoBERTa]")
		return True

	# PHASE 5: possible english:
	if possibly_english:
		if verbose:
			print(f"[ENGLISH by DOMAIN VOCABULARY] (ratio: {domin_english_ratio} >= 0.5)")
		return True

	if verbose:
		print(f"[FAILURE] lingua: {top_language} score: {top_score:.4f}")

	return False

def case_stats(s: str):
	"""Return counts and percentages of lower/upper case letters."""
	l = u = 0
	for ch in s:
			if 'a' <= ch <= 'z':
					l += 1
			elif 'A' <= ch <= 'Z':
					u += 1
	total = len(s)
	total_letters = l + u

	stats = {
		'total_text_length': total,
		'total_letters': total_letters,
		'lower': l,
		'upper': u,
		'lower_pct_total': l / total * 100 if total else 0,
		'upper_pct_total': u / total * 100 if total else 0,
		'lower_pct_letters': l / total_letters * 100 if total_letters else 0,
		'upper_pct_letters': u / total_letters * 100 if total_letters else 0,
	} 

	# if verbose:
	# 	print(stats)

	return stats

def load_spacy_cache(cache_path: str = "spacy_ner_cache.json") -> None:
		"""Load persistent spaCy NER cache from disk into memory."""
		global _SPACY_CACHE
		if os.path.exists(cache_path):
				try:
						with open(cache_path, "r", encoding="utf-8") as f:
								raw_cache = json.load(f)
						# Reconstruct sets (JSON stores sets as lists)
						_SPACY_CACHE = {
								k: {**v, "entities": set(v.get("entities", []))}
								for k, v in raw_cache.items()
						}
				except Exception as e:
						print(f"[CACHE] Warning: Failed to load spaCy cache from {cache_path}: {e}")
						_SPACY_CACHE = {}
		else:
				_SPACY_CACHE = {}

def save_spacy_cache(cache_path: str = "spacy_ner_cache.json") -> None:
		"""Save in-memory spaCy NER cache to disk if modified."""
		global _SPACY_CACHE, _CACHE_DIRTY
		if not _CACHE_DIRTY:
				return

		try:
				# Convert sets to lists for JSON serialization
				serializable_cache = {
						k: {**v, "entities": list(v.get("entities", []))}
						for k, v in _SPACY_CACHE.items()
				}
				with open(cache_path, "w", encoding="utf-8") as f:
						json.dump(serializable_cache, f, indent=2, ensure_ascii=False)
				_CACHE_DIRTY = False
		except Exception as e:
				print(f"[CACHE] Warning: Failed to save spaCy cache to {cache_path}: {e}")

def get_normalized(texts: set) -> set:
	"""Precompute ONCE when the module loads."""
	return {
		re.sub(r"[^A-Za-z0-9]", "", text).upper()
		for text in texts
		if text
	}

def _post_process_(
	labels_list: List[List[str]],
	col: str,
	digit_filtering: str, # 'aggressive' or 'strategic' filtering of digitized keywords
	min_kw_ch_length: int = 3,
	max_kw_word_length: int = 10,
	apply_lemmatization: bool = False, # let embedding-based canonicalization merge singulars, plurals, and casing variations.
	apply_normalization: bool = False, # let embedding-based canonicalization merge synonyms and near-synonym
	apply_global_harmonization: bool = True, # set False for strictly per-sample pre-split cleaning (zero cross-sample stats)
	verbose: bool = False,
) -> List[List[str]]:
	pp_st = time.time()

	if verbose:
		print("-"*50)
		print(f"[POST-PROCESSING]")
		print(f"  ├─ {col}")
		print(f"  ├─ {len(labels_list) if labels_list else 0} labels_list: {type(labels_list)}")
		print(f"  ├─ Stopwords                    : {len(STOPWORDS)}")
		print(f"  ├─ min keyword character length : {min_kw_ch_length}") 
		print(f"  ├─ max keyword length           : {max_kw_word_length}")
		print(f"  ├─ apply_lemmatization          : {apply_lemmatization}")
		print(f"  ├─ apply_normalization          : {apply_normalization}")
		print(f"  └─ digit_filtering              : {digit_filtering}")
		print("-"*50)
	
	if not labels_list:
		if verbose:
			print("\tEmpty input, returning as-is")
		return labels_list

	# CONTEXT-AWARE FILTERING
	PROTECTED_ABBREVIATIONS = {
		'us', 'uk', 'un', 'eu', 'nato', 'usaf', 'usn', 'raf',
		'ussr', 'usa', 'uss', 'hms', 'rms', 'nasa', 'fbi', 'cia'
	}

	PROTECTED_PHRASES = {
		"panzerzug", 
		"panzerfaust", 
		"grossdeutschland", 
		"großdeutschland", 
		"feldwerft", 
		"schwalbe", 
		"stables",
		"medical",
		"steamer",
		"runway",
		"redwing",
		"flakstop",
		"flak",
		"sea sled",
		"x ray",
		"u boat",
		"seal",
		"truck",
		"hotel",
		"eagle",
		"engine",
		"runaway",
		"snail",
		"stuka",
		"wreck",
		"frog",
		"pomp",
	}

	PROTECTED_PLURALS = {
		"united nations",
		"united states",
		"howards",
		"reins",
		"airlines",
		"marines",
		"stables",
		"lines",
		"life savers",
		"pyrotechnics",
		"general motors",
		"marine corps",       # → "marine corp" bug
		"corps",              # standalone too
	}

	PLURALE_TANTUM = {
		"pants", "shorts", "glasses", "scissors", "pliers",
		"tongs", "trousers", "binoculars", "goggles", "barracks",
		"headquarters", "clothes", "belongings", "remains",
		"surroundings", "outskirts", "archives", "overalls",
	}

	PARTICIPAL_ADJECTIVES = {
		"abandoned", "restored", "destroyed", "damaged", "ruined",
		"burned", "broken", "painted", "carved", "decorated",
		"fortified", "occupied", "liberated", "bombed", "shelled",
		"camouflaged", "abandoned", "deserted", "flooded", "coded",
		"limited", "fined",
	}

	GERUND_NOUNS = {
		'building', 'ceiling', 'flooring', 'siding', 'roofing',
		'clothing', 'seating', 'spring', 'evening', 'morning',
		'beginning', 'ending', 'feeling', 'meaning', 'wedding',
	}

	GENERIC_PEOPLE_WORDS = {
		"people", "person", "individual",
	}

	# People nouns dropped ONLY when quantified by a leading number ("105 officers", "three men", "four soldiers"),
	# while preserved as standalone/descriptive visual keywords ("soldiers", "wounded soldiers", "refugee children").
	QUANTIFIED_PEOPLE_WORDS = GENERIC_PEOPLE_WORDS | {
		"individuals",
		"man", "men", "woman", "women", "child", "children", "boy", "boys", "girl", "girls",
		"officer", "officers", "soldier", "soldiers", "troop", "troops",
		"sailor", "sailors", "marine", "marines", "airman", "airmen",
		"infantryman", "infantrymen", "rifleman", "riflemen",
		"recruit", "recruits", "cadet", "cadets", "crew", "crews",
		"staff", "worker", "workers", "civilian", "civilians",
		"prisoner", "prisoners", "patient", "patients", "victim", "victims",
		"refugee", "refugees", "veteran", "veterans", "member", "members",
		"volunteer", "volunteers", "student", "students", "agent", "agents",
		"casualty", "casualties", "wounded", "dead",
	}

	GENERIC_FAMILY_WORDS = {
		"brother", "sister", "brothers", "sisters",
		"cousin", "nephew", "niece", "sibling",
		"mother", "father", 
		"daughter", "son",
		"uncle", "aunt",
		"grandfather", "grandmother", "grandma", "grandpa",
		"granddaughter", "grandson", "godfather", "godmother",
		"parent", "grandparent"
	}

	GENERIC_TECH_WORDS = {
		"equipment", "system", 
		"piece", "variant",
		"supply",
	}

	GENERIC_METADATA_WORDS = {
		"sample", 
		"analysis", 
		"section", 
		"segment",
		"identifier",
		"number",
		"volume",
		"numbered",
		"chart", "graph", "graf", 
		"diagram", 
		"plot",
		"issue",
		"problem",
		"sketch", 
		"sketching", 
		"schematic",
		"date", 
		"version", "revision", "edition",
		"project",
		"series",
		"model", 
		"nickname",
		"class",
		"classes",
	}

	NUMBER_WORDS = {
		"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", 
		"eleven", "twelve", 
		"twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety", 
		"hundred", "thousand", "million", "billion",
	}

	ORDINALS = {
		"first", "second", "third", "fourth", "fifth", "sixth",
		"seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth",
		"thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth", "nineteenth",
		"twentieth", "thirtieth", "fortieth", "fiftieth", "sixtieth", "seventieth", "eightieth", "ninetieth",
		"hundredth", "thousandth", "millionth",
	}

	_WORD_ORDINAL_RE = re.compile(
		r'^(?:'
		r'first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|'
		r'eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|'
		r'twentieth|thirtieth|fortieth|fiftieth|sixtieth|seventieth|eightieth|ninetieth|hundredth|thousandth|millionth|'
		r'(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[- ](?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)'
		r')$',
		re.IGNORECASE
	)

	# BASE COLORS (Safe as single words)
	COLORS = {
		"color",
		"red", "orange", "yellow", "green", "blue", "indigo", "violet",
		"purple", "pink", "brown", "black", "white", "gray", "grey",
		"beige", "teal", "cyan", "magenta", "crimson", "khaki",
		"turquoise", "lavender", "coral",
		# New historical base colors
		"drab", "slate", "ochre", "umber", "maroon",
	}

	# AMBIGUOUS COLORS 
	# (Only count as colors when mixed with other color words)
	# prevents filtering "sea plane", "olive tree", "neutral zone", "sky background"
	AMBIGUOUS_COLORS = {
		"olive", 
		"neutral", 
		"sea", 
		"sky", 
		"ocean", 
		"gull",
	}

	# MODIFIERS (Shades and Finishes)
	COLOR_MODIFIERS = {
		"dark", "light", "medium", "pale", "extra", "deep", 
		"bright", "mixed", "high",
		"gloss", "glossy", "matte", "matt", "flat", "satin", 
		"specular", "non-specular", "ns", "anti-searchlight"
	}

	# COLOR NOUNS (Words that describe the application of the paint)
	COLOR_NOUNS = {
		"paint", "finish", "scheme", "color", "colour", "shade", "tone", "overall"
	}

	IMAGE_DESCRIPTORS = {
		"black and white image",
		"black and white photo",
		"black and white photograph",
		"black and white photography",
		"monochrome photograph",
		"monochrome photography",
		"vintage black and white photograph",
		"vintage black and white photography",
		"vintage photograph",
		"black and white",
		"black & white", 
		"B/W", 
		"B&W",
		'B and W',
		'album',
		'photograph',
		'photographs',
		'photo',
		'photos',
		'picture',
		'pictures',
		'postcard',
		'poster',
	}

	WW_THEATRE_PHRASES = re.compile(
		# Matches "[Adjective/Direction] Front" or "[Adjective/Direction] Theater"
		r'^(?:eastern|western|northern|southern|pacific|european|african|'
		r'italian|balkan|caucasus|north african|home|island)\s+'
		r'(?:front|theater|theatre|campaign)$',
		re.IGNORECASE
	)

	COUNTRY_MODIFIERS = re.compile(
		r'^(?:U\.?S\.?|United States|U\.?K\.?|United Kingdom|U\.?S\.?S\.?R\.?|Soviet Union|U\.?N\.?)\s+\w',
		re.IGNORECASE
	)

	SHIP_PREFIXES = re.compile(
		r'^(?:U\.?S\.?S\.?|H\.?M\.?S\.?|S\.?S\.?)\s+', 
		re.IGNORECASE
	)

	FULL_SPAN_FALSE_POSITIVES = {
		"luncheon",
		"victory garden",
		"mine crater",
		"first aid",
		"first aid rest room",
		"wild west",
		"wild west show",
		# add more as they appear in your data
	}

	ALLOWED_ACRONYMS = {
		"ARC", # American Red Cross
		"TAZ", # Tous Azimuts
		"RAD", # Reichsarbeitsdienst (Reich Labour Service)
		"BAR", # Browning Automatic Rifle
		"SLAC", # Stanford Linear Accelerator Center
		"IBM", # International Business Machines
		"SAAB", # Swedish Aeroplane AB
		"SHAPE", # Supreme Headquarters Allied Powers Europe
		"VCR", # Veterans of Foreign Wars
		"ARVN", # Army of the Republic of Vietnam
		"CTV", # Corpo de Truppe Volontarie !!! double check
		"RATAN", # Radar and Television Aid to Navigation
		"BOAC", # British Overseas Airways Corporation
		"ARCH",
		"HRPE", # Hampton Roads Port of Embarkation
		"ICEM", # Intergovernmental Committee for European Migration
		"UTTAS",
		"BLDG",
		"USOMC",
		"DAF",
		"SNJ",
		"LSM",
		"NWP",
		"ACA", # Aero Club of America
		"NAA", # National Aeronautic Association
		"UCLA",
		"NASA", "NATO", "ANZUS", "SEATO",
		"USAAF","SAAF", "AAF", "USAF", "USAAC", "USMC",
		"RAF", 'RAAF', 'SAAF', "IDF", 'RCAF', 'USSR', 'FASF',
		"USN", 
		"NAS", # Naval Air Station
		"USCG", "USO", "USMA",'USCGC',
		"CIA", "FBI", "AFGE",
		"RNZN",
		'WAAC', 'WAAF', 'WACS', 'WRNS', 'WASP','WAFS', 'WFTD', 'WAF',
		"WAC",
		"ANZAC",
		"RCAF",
		"RNZAF", 
		"CARE",
		"HOLC",
		"NAACP",
		"NCO",
		'CBS', 'NBC', 'ABC', 'CNN', 'BBC',
		'USPHS', 'USAAMC',
		'NACA',
		'AWACS',
		'ASW',
		'HMS',
		'HMNZS', # His Majesty's New Zealand Ship
		'IJN',
		'USAT',
		'SHAEF',
		'AMCOM',
		'AMVETS',
		'USO',
		'ROTC',
		'LLD',
		'AMTRACS',
		'WWII',
		'WWI',
		'YMCA',
		'YWCA',
		'MEDEVAC',
		'CASEVAC',
		'DSC',
		'AEF',
		'AEC', 'AEC ACV',
		'CIO', "CIO PAC",
		'TNT',
		'AFHQ',
		'USIS',
		'ATS',
		'RNAS',
		'FAA',
		'NARS',
		'NATS',
		'PBM',
		'NATS PBM',
		'DUKW', 'DUCK',
		'LCVP', # landing craft, vehicle, personnel 
		'AAMVA', # American Association of Motor Vehicle Administrators
		'UNRRA', # United Nations Relief and Rehabilitation Administration
		'RATOG', # Rocket Assisted Take Off Gear
		'JATO', #  jet-assisted take-off
		'RATO', # ocket-assisted take-off
		'AFDU', # Air Fighting Development Unit
		'AFDS', # Air Fighting Development Squadron
		'NRAB', # National Railroad Adjustment Board
		'GHQAF', # General Headquarters Air Force
		'JABO', # Jagdbomber
		'AHEPA', # American Hellenic Educational Progressive Association
		'CIC', # Central Intelligence Corps
		'CCC', # Civilian Conservation Corps
		'USS',
		'USS LCI',
		'DAK', # Destroyer, Anti-Submarine, Kamikaze
		'DShK',
		"DDT",
		"TAIC", # 
		"AVRE", # Aerial Vehicle Reconnaissance Equipment
		"CNAF", # Commercial National Financial Corporation
		"ARV", # Aerial Rocket Vehicle
		"AFC", # Air Force Command
		'AFL', # American Federation of Labor
		'LCI', # Landing Craft Infantry
		'LVT', # Landing Vehicle Tracked
		'SATC', # 
		'WAC',
		'UHF',
		'POW',
		'VIP',
		'APC',
		'KCMG',
		'ARC',
		'CSG',
		'GAR',
		'MRP',
		'LCT',
		'ADC',
		'AFL CIO',
		'LST',
		'DSM',
		'CBE',
		'ECA',
		'UMW',
		'WPA',
		'DSM',
		'AGO',
		'CSO',
		'CMTC',
		'COTS',
		'GSW',
		'GHQ',
		'CAC',
		'DSO',
		'EAA',
		'AAA',
		'TWA',
		'PBY',
		'LSI',
		'HVAR', # High Velocity Aircraft Rocket
		'CBI',
		'PBJ',
		'ALSIB',
		'SBD',
		'AVG',
		'DFC',
		'PBJ',
		'TBM',
		'TBF',
		'GMC',
		'HVSS',
		'LCU',
		'OCU',
		'OTU',
		'SPG',
		'PAK',
		'PTRS',
		'ADGZ',
		'VDCN',
		'LKW',
		'LSSAH',
		'USMCR',
		'QMC',
		'BDSW',
		'SPD',
		'EAC',
		'OJE',
		'LCV',
		'LCP',
		'TBD',
		'PTRB',
		'PTRD',
		'PKW',
		'XPBB',
		'NKVD',
		'YANK',
		'SES',
		'LCM',
		'SPAR',
		'MAMAS',
		'SRE',
		'LCA',
	}

	ALLOWED_SINGLE_LETTERS = {
		"a", 
		"b", 
		"c", 
		"d", 
		"e", 
		"i", 
		"j", 
		"k",
		"m", # 'Marder III Ausf. M'
		"n", 
		"p", 
		"v", 
		"x", 
		"w", 
		"s",
		"t", # T Bone
		"u", 
		"o",
	}

	FULL_ENGLISH_ALPHABET = set(string.ascii_lowercase) # 26 English alphabet letters
	ALLOWED_SINGLE_LETTERS = FULL_ENGLISH_ALPHABET

	HONORIFICS = {
		"mr", 
		"mr.",
		"mrs", 
		"mrs.",
		"ms",
		"miss",
		"dr", "dr.", "d.r.",
		"prof", "prof.", "proffs", "proffs.", "professor",
		"sir",
		"shah",
		"khan",
		"sultan",
		"emir",
		'czar',
		"prince",
		"princess",
		"prins",
		"king",
		# "queen",
		"lord",
		"madam",
		"mme.", 
		"madame",
		'agha',
		'sheikh',
		'maharaja', 
		'maharani', 
		'mughal',
	}

	IRRELEVANT_NAMES={
		'allison',
		'ally',
		"abdullah",
		'angus',
		'beth',
		'earl',
		'faisal',
		'andrew',
		'philip', 
		'phillip',
		'robert',
		'jill', 
		'jillian', 'jillianne',
		'edwin',
		'felix',
		'frank',
		'holger',
		'john',
		'braden',
		'francisco',
		'frank', 
		'jake', 'jonah',
		'natanya', 'nathans', 'nevin', 'thio', 
		'tiffany', 'tiffany',
		'riker',
		'harvey',
		'savannah',
		'vanessa',
		'linnaeus',
		'douglas', 
		'dorris',
		'jim', 
		'tyler', 
		'Joe', 
		'william', 
		'baldwin', 
		'james', 
		'jameson',
		'ethel',
		'marina',
		'christie',
	}

	ALLOWED_ACRONYMS = get_normalized(texts=ALLOWED_ACRONYMS)

	CANONICAL_COMPOUNDS = {
		# -off compounds
		r'\btake[- ]off\b': 'takeoff',
		r'\blift[- ]off\b': 'liftoff',
		r'\bblast[- ]off\b': 'blastoff',
		r'\bdrop[- ]off\b': 'dropoff',
		r'\bstand[- ]off\b': 'standoff',
		
		# -down compounds
		r'\btouch[- ]down\b': 'touchdown',
		r'\bcount[- ]down\b': 'countdown',
		r'\bshut[- ]down\b': 'shutdown',
		
		# -out compounds
		r'\bblack[- ]out\b': 'blackout',    # Wartime light blackouts
		r'\bfall[- ]out\b': 'fallout',      # Nuclear / radiation fallout
		r'\bdug[- ]out\b': 'dugout',        # Trenches / military dugouts
		r'\blook[- ]out\b': 'lookout',
		r'\bhide[- ]out\b': 'hideout',

		# -up compounds
		r'\bpin[- ]up\b': 'pinup',          # Nose art / morale topic
		r'\bmock[- ]up\b': 'mockup',        # Aircraft / weapon prototypes
		r'\bclose[- ]up\b': 'closeup',      # Photographic shots
		r'\bline[- ]up\b': 'lineup',
		r'\bbuild[- ]up\b': 'buildup',      # Troop / military buildup
		
		# Aviation & military equipment compounds
		r'\bbi[- ]plane\b': 'biplane',
		r'\btri[- ]plane\b': 'triplane',
		r'\bsea[- ]plane\b': 'seaplane',
		r'\btaxi[- ]ing\b': 'taxiing',
		r'\btaxi[- ]way\b': 'taxiway',
		r'\bski[- ]ing\b': 'skiing',
		r'\bfly[- ]over\b': 'flyover',
		r'\bair[- ]strip\b': 'airstrip',
		r'\bdrop[- ]zone\b': 'dropzone',
		r'\bpill[- ]box\b': 'pillbox',
		r'\bflame[- ]thrower\b': 'flamethrower',
	}

	TIME_UNITS = {
		"second", "seconds", "sec", "secs",
		"minute", "minutes", "min", "mins",
		"hour", "hours", "hr", "hrs",
		"day", "days",
		"week", "weeks",
		"month", "months",
		"year", "years", "yr", "yrs",
		"decade", "decades", "century", "centuries",
	}

	# Multilingual month and season names common in historical archives and Europeana
	# (English, French, German, Italian, Spanish, Portuguese, Dutch, etc.)
	_MONTHS_SEASONS = (
		r'(?:'
		# English
		r'january|february|march|april|may|june|july|august|september|october|november|december|'
		r'jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|'
		# French
		r'janvier|fevrier|février|mars|avril|mai|juin|juillet|aout|août|septembre|octobre|novembre|decembre|décembre|'
		r'janv|fevr|févr|juil|'
		# German
		r'januar|janner|jänner|februar|marz|märz|april|mai|juni|juli|august|september|oktober|november|dezember|dez|'
		# Italian / Spanish / Portuguese
		r'gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre|ottobre|novembre|dicembre|genn|febb|sett|dic|'
		r'enero|febrero|abril|mayo|junio|julio|setiembre|octubre|diciembre|ene|abr|'
		r'janeiro|fevereiro|marco|março|maio|junho|julho|setembro|outubro|'
		# Dutch / Other European
		r'januari|februari|maart|mei|augustus|ianuarie|februarie|martie|iunie|iulie|octombrie|noiembrie|listopad|tammikuu|elokuu|joulukuu|'
		# Seasons (EN, FR, DE, IT, ES)
		r'spring|summer|autumn|fall|winter|printemps|ete|été|automne|hiver|'
		r'fruhling|frühling|sommer|herbst|primavera|verano|otono|otoño|invierno|inverno'
		r')'
	)

	# Expanded historical year regex: covers years from 1400 to 2099
	_YEAR_4DIGIT = r'(?:1[4-9]|20)\d{2}'

	# Chronological catalog subdivisions / museum subject facets appended with years:
	# Matches: "Battles 1691", "Wars 1702", "Siege 1689", "Costume 1750", "Fashion 1910", "Exhibition 1900"
	_CATALOG_FACET_WORDS = (
		# 1. Military events / conflicts
		r'battles?|wars?|sieges?|campaigns?|conflicts?|treaties|rebellions?|revolutions?|expeditions?|'
		# 2. Museum, clothing & cultural subject headings
		r'costumes?|fashions?|clothing|dress(?:es)?|portraits?|paintings?|prints?|engravings?|drawings?|maps?|'
		# 3. Civil & historical events
		r'exhibitions?|expositions?|fairs?|olympics?|elections?'
	)

	_ROMAN_MONTH = r'(?:XII|XI|IX|IV|V?I{1,3}|X)'

	TEMPORAL_NOISE_RE = re.compile(
		rf'(?:'
		# 1. Dates with a 4-digit year in multiple languages:
		# "November 1962", "12 August 1945", "14 aout 1914", "14 août 1914", "August 3rd, 1918", "spring of 1940", "15 mai 1940", "circa 1944", "early 1900", "est 1857"
		rf'(?:^|\b)(?:c\.|circa|early|mid|late|in|during|le|en|du|de|vom|im|in\s+der|del|el|al)?\s*'
		rf'(?:'
		rf'(?:\d{{1,2}}(?:st|nd|rd|th|er|e|de|a|o)?\.?\s+(?:of\s+|de\s+|du\s+|d\'|von\s+|di\s+|del\s+)?\s*)?{_MONTHS_SEASONS}\.?'
		rf'(?:\s+\d{{1,2}}(?:st|nd|rd|th|er|e|de|a|o)?\.?)?'
		rf'(?:,?\s+(?:of\s+|de\s+|du\s+|d\'|von\s+|di\s+|del\s+)|,?\s*){_YEAR_4DIGIT}\b|'
		rf'{_YEAR_4DIGIT}\s+(?:of\s+|de\s+|du\s+|d\'|von\s+|di\s+|del\s+)?{_MONTHS_SEASONS}\b'
		rf')|'
		# 1b. Roman-numeral month dates: "16-X-1932", "16.X.1932", "16/X/1932", "X-1932", "1932-X-16"
		rf'^(?:\d{{1,2}}[-/. ])?{_ROMAN_MONTH}[-/. ]{_YEAR_4DIGIT}$|'
		rf'^{_YEAR_4DIGIT}[-/. ]{_ROMAN_MONTH}(?:[-/. ]\d{{1,2}})?$|'
		# 2. Standalone years with prefixes / decades:
		rf'^(?:(?:c\.?|ca\.?|circa|early|mid|late|est\.?|established|founded|built|around|about|approx\.?|post|pre)[- ]+)?{_YEAR_4DIGIT}(?:s|\'s)?\b|'
		# 3. Calendar dates WITHOUT a year in multiple languages: "14 aout", "1 October", "1. Mai", "le 14 juillet", "October 1st", "4th of July"
		rf'^(?:le\s+|el\s+|il\s+)?\d{{1,2}}\.?(?:st|nd|rd|th|er|e|de|a|o)?\s+(?:of\s+|de\s+|d\'|von\s+|di\s+)?{_MONTHS_SEASONS}\.?$|'
		rf'^(?:le\s+|el\s+|il\s+)?{_MONTHS_SEASONS}\.?\s+\d{{1,2}}(?:st|nd|rd|th|er|e|de|a|o)?\.?$|'
		# 4. Chronological catalog facets: "Battles 1691", "Siege 1689", "Costume 1750", "Exhibition 1900"
		rf'^(?:{_CATALOG_FACET_WORDS})\s+{_YEAR_4DIGIT}(?:[-–]\d{{2,4}})?$|'
		# 5. Century expressions in English, French, German, Italian, Spanish:
		# "19th-century", "18th cent.", "12th century", "20e siècle", "20ème siècle", "20. Jahrhundert", "XX secolo", "siglo XIX"
		rf'^(?:c\.|circa|early|mid|late)?[- ]*(?:\d{{1,2}}(?:st|nd|rd|th|e|er|ème|eme)?\.?|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|twentieth|twenty[- ]first)[- ]+(?:centur(?:y|ies)|cent\.?|siècle|siecle|s\.|jahrhundert|jh\.?|secolo|sec\.?|siglo)$'
		rf')',
		re.IGNORECASE
	)

	# Metadata, Dimensions, and Time Units
	# Matches: "No. 1234", "Photo 12", "50 feet", "12 mm", "14 months", "1 day", "14 years", "83-Footer", "25-meter", "1000 pounders", "fifteen pounder", "one-pounder"
	_MEASUREMENT_AND_TIME_UNITS = (
		r'(?:feet|foot|ft|footers?|inch|inches|in|inchers?|long|meters?|metres?|m|mm|cm|miles?|km|'
		r'lbs?|pounds?|pounders?|pdr\.?|kg|tons?|tonners?|'
		# Time units:
		r'seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?|yrs?|decades?)'
	)

	# Metadata, Serial Numbers, and Dimensions
	# "No. 1234", "Photo 12", "model 18", "Type 92", "100-class", "3rd Class", "Class 5", "50 feet", "100 ft", "12 mm", "83-Footer", "25-meter"
	# Note: 'building' and 'bldg' are kept so labels like 'Building #481', 'Building #61' can be canonicalized to 'building' via clustering.
	_PREFIXES = r'(?:class|no\.?|number|model|type|photo|negative|plate|box|series|item|vol\.?|volume|fig\.?|figure)'
	_NUM_OR_WORD = (
		r'(?:\d+[A-Za-z]?|'
		r'one|two|three|four|five|six|seven|eight|nine|ten|'
		r'eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|'
		r'twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|'
		r'hundred|thousand)'
	)
	METADATA_DIMENSION_RE = re.compile(
		rf'^{_PREFIXES}[- ]*(?:#|no\.?|number)?[- ]*{_NUM_OR_WORD}$|'
		rf'^(?:\d{{1,4}}(?:st|nd|rd|th)?|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+)[- ]*class(?:es)?$|'
		rf'^(?:{_NUM_OR_WORD}[- ]*)+{_MEASUREMENT_AND_TIME_UNITS}$',
		re.IGNORECASE
	)

	# High-Value Military/Aviation/Armor Designations
	MILITARY_DESIGNATION_RE = re.compile(
		r'\b(?:'
		# 1. Compact and chained codes: M4, M10, MG34, ISU152, M1911, P51D, A6M2, B5N2, M4A3E8, M6A2E1
		r'[A-Za-z]{1,4}\d{1,4}(?:[A-Za-z]{1,3}\d{0,3})*|'
		# 2. Standard hyphenated/spaced models (B-17, B-17G, P-51, C-47, A-20, T-34, U-505, PT-109, F-6D-15-NA)
		r'[A-Za-z]{1,4}[- ]\d{1,4}[A-Za-z]?(?:/\d{1,3})?|'
		# 3. German models & wings (Bf 109, Fw 190, Ju 87, He 111, Me 262, Flak 18, Pak 40, JG 53)
		r'(?:Bf|Fw|Ju|He|Me|Ar|Do|Hs|Ta|Flak|Pak|Kwk|JG|KG|ZG|StG|SG|LG|NJG)[- ]?\d{1,4}[A-Za-z]?|'
		# 4. Numbered divisions/formations with MANDATORY descriptive branch (no trailing '?')
		# e.g., '101st Airborne', '761st Tank Battalion', '1st Cavalry'
		r'\d{1,4}(?:st|nd|rd|th)\s+(?:Airborne|Infantry|Armored|Armoured|Division|Regiment|Battalion|Army|Corps|Squadron|Group|Wing|Fleet)'
		r')\b',
		re.IGNORECASE
	)

	# ORDINAL & ECHELON PATTERNS (Administrative Unit Filter)
	# Matches:
	#   - Digits with standard suffixes: "1st", "2nd", "3rd", "79th"
	#   - Military 'd' suffix: "162d", "332d"
	#   - Bare numbers: "109 Infantry", "27 Division"
	#   - Roman numerals: "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "VIIIth", "X"
	#   - Word ordinals: "First", "Second", "Third", ..., "Seventy-First", "Thirty-Fifth"
	_ORDINAL_PATTERN = (
		r'(?:'
		r'\d{1,4}(?:st|nd|rd|th|d)?\.?|'
		r'(?:X{1,3}(?:IX|IV|V?I{0,3})|IX|IV|V?I{1,3}|V)(?:st|nd|rd|th)?\.?|'
		r'first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|'
		r'eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|'
		r'twentieth|thirtieth|fortieth|fiftieth|sixtieth|seventieth|eightieth|ninetieth|hundredth|'
		r'(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[- ](?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)'
		r')'
	)

	# Modifiers that precede aviation echelons
	# "Fighter Group", "Tactical Fighter Wing", "Bomb Squadron", "Special Sqn", "Fighter Training Squadron"
	_AIR_ROLES = (
		r'(?:(?:tactical\s+)?fighter(?:\s+bomber)?|pursuit|bomb(?:er)?|bombardment|'
		r'reconnaissance|recon|observation|transport|troop\s+carrier|air\s+commando|'
		r'photo(?:graphic)?(?:\s+reconnaissance|\s+recon)?|'
		r'special|training|fighter\s+training)\s+'
	)

	_NATIONALITY_MODIFIERS = r'(?:U\.?S\.?(?:A\.?)?|United States|British|Royal|French|German|Soviet|Russian|Allied)'

	# Modifiers that precede ground echelons
	# "Infantry Division", "Armored Brigade", "Parachute Battalion"
	_GROUND_ROLES = (
		r'(?:infantry|inf\.?|armored|armoured|cavalry|cav\.?|'
		r'airborne|parachute(?:\s+infantry|\s+artillery)?|glider(?:\s+infantry)?|'
		r'engineer|engineers|combat\s+engineer|engr\.?|'
		r'c\.?a\.?(?:\s+corps)?|coast\s+artillery|f\.?a\.?|field\s+artillery|a\.?a\.?|anti[- ]aircraft|'
		r'artillery|arty\.?|transportation|colored\s+infantry|'
		rf'{_NATIONALITY_MODIFIERS}|'
		r'(?:[A-Za-z]\.?)+(?:\s+(?:[A-Za-z]\.?)+)?)\s+' # catches state/regional qualifiers like "71st New York Infantry", "62nd C.A. Corps"
	)

	_ECHELON_PATTERN = (
		# 1. High command echelons
		# "Third Army", "12th Army Group", "V Corps", "VII Army Corps", "8th Army Headquarters"
		r'(?:army\s+group|army(?:\s+headquarters|\s+hq)?|(?:army\s+)?corps(?:\s+headquarters|\s+hq)?)|'
		
		# 2. Ground echelons (with or without branch role):
		# "79th Division", "102nd Infantry Division", "3rd Armored Division", "101st Airborne Division",
		# "73rd Infantry Brigade", "111th Infantry Regiment", "555th Parachute Infantry Battalion", "328th Infantry Detachment",
		# "14th Cavalry Group", "35th Artillery Group", "62nd C.A. Corps", "150th Rgt RAC", "1st Battalion RTR",
		# and reversed branch notation: "5th Regiment Marines", "Fifth Division Marines", "Fourth Division Marine"
		rf'(?:{_GROUND_ROLES})?(?:div\.?|division|brig\.?|brigade|reg\.?|regt\.?|rgt\.?|regiment|bn\.?|battalion|group|groups|corps|det\.?|detachments?|company|co\.?|battery|bty\.?|troop|platoon|plt\.?|squad)(?:\s+(?:artillery|infantry|marines?|cavalry|engineers?))?|'
		
		# 3. Reversed regiment / division notation
		# "328th Regiment Infantry", "71st Regiment Infantry", "5th Regiment Marines"
		r'(?:reg\.?|regt\.?|rgt\.?|regiment|div\.?|division|bn\.?|battalion)\s+(?:infantry|marines?)|'
		
		# 4. Standalone combat branches acting as echelons (with optional leading role modifier):
		# "53rd Infantry", "1st Engineer Infantry", "27th Marines", "3rd Campaign", "102nd Engineers", "9th Cavalry", "9th Field Artillery", "129th F.A.", "10th Armored"
		rf'(?:{_GROUND_ROLES})?(?:infantry|inf\.?|armored|armoured|campaign|marines|cavalry|cav\.?|engineers?|engr\.?|engrs\.?|arty\.?|artillery|f\.?a\.?|field\s+artillery|c\.?a\.?|coast\s+artillery|a\.?a\.?|anti[- ]aircraft|detachments?|det\.?)|'
		
		# 5. Air echelons (with or without mission role):
		# "56th Fighter Group", "20th Pursuit Group", "50th Tactical Fighter Wing", "7th Photo Group", "First Tactical AF", "40 Sqn", "551st Fighter Training Squadron"
		rf'(?:{_AIR_ROLES})?(?:group|squadron|sqdn\.?|sqn\.?|wing)|tactical\s+af|'
		
		# 6. Naval formations: 
		# "6th Fleet", "Fifth Fleet", "Third Fleet Landing Force"
		r'fleet(?:\s+landing\s+force)?|'
		
		# 7. Administrative districts, military unit acronyms & abstract concepts
		# "16th Dist", "22nd Amendment", "20th Century", "19th-century", "18th cent.", "Third Term", "Congress", "1st FG", "14th PRS", "15thTRS", "1ST P.C.", "1st CBW", "1st GMTAP", "51st MTAP", "67th TRG", "7th RTR", "38th Parallel", "3rd order"
		r'dist\.?|district|amendment|centur(?:y|ies)|cent\.?|term|congress|fg|fs|bs|bg|bw|cbw|prg|prs|trg|trs|nfs|id|pir|rac|rtr|gmtap|mtap|p\.?c\.?|(?:[a-z]\.){2,4}|armor|assault|parallel|orders?'
	)

	_SUFFIX = (
		r'(?:\s+(?:associations?|assn\.?|societ(?:y|ies)|veterans?|photos?|photographs?|pics?|pictures?|images?|'
		r'exhibits?|exhibitions?|displays?|memorials?|monuments?|museums?|reunions?|'
		r'tournaments?|competitions?|games?|parades?|reviews?|inspections?|drills?|'
		r'maneuvers?|manoeuvres?|exercises?|ceremon(?:y|ies)|events?|sectors?|areas?|zones?|'
		r'lines?|positions?|perimeters?|posts?|camps?|spearheads?|expeditions?|formations?|'
		r'bands?|band\s+members?|riflem[ae]n|fighters?|plaques?|labels?|members?|soldiers?|troops?|'
		r'personnel|officers?|presidents?|commanders?|generals?|colonels?|captains?|chiefs?|leaders?|directors?|chairm[ae]n|secretar(?:y|ies)|chaplains?|historians?|'
		r'army|navy|men|guards?|infantrym[ae]n|markers?|patch(?:es)?|insignia|badges?|crests?|banners?|flags?|'
		r'headquarters|hq|ng|national\s+guard|rac|rtr|raf|usmc|usaf|usn|'
		r'rainbow|earthquakers|screaming\s+eagles|all\s+american|big\s+red\s+one|hell\s+on\s+wheels|polar\s+bear|red\s+bull|timberwolf|iron\s+division)){0,3}'
	)

	# Matches generic numbered/ordinal echelons across 2-token and 3-token variations, plus veteran/alumni associations, photo collections, exhibits, events/tournaments, and sectors/zones:
	GENERIC_ECHELON_RE = re.compile(
		rf'^(?!first\s+aid\b)(?:{_NATIONALITY_MODIFIERS}\s+)?(?:'
		rf'{_ORDINAL_PATTERN}[- ]+(?:{_NATIONALITY_MODIFIERS}\s+)?(?:{_ECHELON_PATTERN})|'
		rf'(?:(?:no\.?\s*)?\d{{1,4}}(?:st|nd|rd|th|d)?\.?)[- ]+(?:{_NATIONALITY_MODIFIERS}\s+)?(?:{_ECHELON_PATTERN})|'
		rf'(?:squadron|sqdn\.?|sqn\.?)\s+\d{{1,4}}|'
		rf'\d{{1,4}}(?:st|nd|rd|th|d)\.?[- ]*(?:[A-Za-z]\.?){{2,6}}'
		rf'){_SUFFIX}$',
		re.IGNORECASE
	)

	def should_keep_numeric_label(label: str, max_digit_ratio: float = 0.45) -> bool:
		# If no digits exist, it's not a numeric label; keep it
		if not any(c.isdigit() for c in label):
			return True
		
		# 1. Pure numbers, code strings, or punctuation with no letters ("1936", "2-8-4", "100/50") -> DROP
		letters = [c for c in label if c.isalpha()]
		if not letters:
			return False

		# Drop standalone numeric ordinals ("369th", "1st", "2nd", "82nd") ──
		if re.match(r'^\d{1,4}(?:st|nd|rd|th)$', label.strip(), re.IGNORECASE):
			return False

		# 1b. Quantified generic headcounts or time units ("105 officers", "3 men", "20 soldiers", "10 days") -> DROP
		parts = label.strip().split()
		if len(parts) == 2 and (parts[0].isdigit() or parts[0].lower() in NUMBER_WORDS):
			if parts[1].lower() in (QUANTIFIED_PEOPLE_WORDS | GENERIC_FAMILY_WORDS | TIME_UNITS):
				return False

		# 2. Date expressions ("November 1962", "Spring 1943", "1940s", "circa 1944") -> DROP
		if TEMPORAL_NOISE_RE.search(label):
			return False
		
		# 3. Metadata or pure dimension markers ("No. 1234", "50 ft") -> DROP
		if METADATA_DIMENSION_RE.search(label):
			return False
		
		# 4. Discard generic numbered military echelons
		# Prevents ungroundable administrative units from contaminating CLIP fine-tuning
		if GENERIC_ECHELON_RE.match(label.strip()):
			return False

		# 4b. Discard geographic references combined with years/numbers (e.g. 'Pittsburgh 1910')
		if is_stopword(label):
			return False

		# 5. Recognized military aircraft, armor, weapon, or unit pattern -> KEEP
		if MILITARY_DESIGNATION_RE.search(label):
			return True
		
		# 6. Fallback: 
		# If label has lots of words but low digit ratio ("Boeing model 307 stratoliner") -> KEEP
		# But discard if digits dominate the string (> max_digit_ratio)
		digit_count = sum(1 for c in label if c.isdigit())
		digit_ratio = digit_count / len(label)
		if digit_ratio > max_digit_ratio:
			return False

		return True

	def filter_digits(keywords: list, approach: str, verbose: bool = False) -> list:
		if approach=="aggressive":
			standarized_labels = [
				keyword 
				for keyword in keywords 
				if not any(char.isdigit() for char in keyword)
			]
		elif approach=="strategic":
			standarized_labels = [
				kw 
				for kw in keywords 
				if should_keep_numeric_label(kw)
			]
		else:
			raise ValueError(f"Invalid approach: {approach} - choose from ['aggressive', 'strategic']")

		if standarized_labels != keywords and verbose:
			print(f"[STANDARIZED ({approach})] {keywords} -> {standarized_labels}")

		return standarized_labels

	def should_skip_by_case(
		label: str,
		uppercase_bound_thresh: float = 0.75,
		min_meaningful_word_length: int = 4,
		verbose: bool = False,
	) -> bool:
		"""
		Decide whether to skip a label based on capitalization patterns and OCR noise.
		Rules (applied in order):
				1. Fast Path: In ALLOWED_ACRONYMS                → KEEP (False)
				2. Stray 1-letter fragment (not in ALLOWED_SINGLE_LETTERS)  → SKIP (True)
				3. Single-word, all-caps in PROTECTED_PLURALS               → KEEP (False)
				4. Single-word, all-caps short noise (<= min_length)        → SKIP (True)
				5. High uppercase ratio (> thresh) on short text (<= min)   → SKIP (True)
				6. Otherwise (TitleCase, lowercase, or long text)           → KEEP (False)
		Args:
				label: The phrase/word to evaluate.
				uppercase_bound_thresh: Ratio threshold (0.0–1.0) above which short text is skipped.
				min_meaningful_word_length: Minimum character length to bypass uppercase filtering.
				verbose: Print diagnostic log messages.
		Returns:
				True  → skip / drop this label
				False → keep this label
		"""

		if label.lower() in PROTECTED_PHRASES:
			if verbose:
				print(f"\t[CASE PRESERVED] {repr(label):<55} protected military phrase")
			return False

		# ── FAST PATH: Military & Alphanumeric Models ──
		# Protects C-47, B-17, D.H. 4, S.E-5, R-6, T-34 from being killed by the <= 8 char shouting rule
		if any(c.isdigit() for c in label) and MILITARY_DESIGNATION_RE.search(label):
			if verbose:
				print(f"\t[CASE PRESERVED] {repr(label):<55} recognized military designation")
			return False

		# Normalized Acronym Allowlist 
		# Matches 'D.S.C.', 'D.S.C', 'DSC', 'PO W', 'U.S.A.F.', 'WASP', 'DSC', 'WAFS', 'POW' in O(1) time
		clean_acronym_key = re.sub(r"[^A-Za-z0-9]", "", label.strip()).upper()
		if clean_acronym_key in ALLOWED_ACRONYMS:
			if verbose:
				print(f"\t[CASE PRESERVED] {repr(label):<55} allowed acronym ({clean_acronym_key})")
			return False

		# Plural of allowed acronym in ALL-CAPS (e.g. 'WASPS' -> 'WASP', 'POWS' -> 'POW', 'NCOS' -> 'NCO')
		if clean_acronym_key.endswith("S") and clean_acronym_key[:-1] in ALLOWED_ACRONYMS:
			if verbose:
				print(f"\t[CASE PRESERVED] {repr(label):<55} allowed plural acronym ({clean_acronym_key[:-1]} + S)")
			return False

		# 2. STRAY SINGLE-LETTER FRAGMENT FILTER 
		# Flags OCR artifacts like "Tank j" while allowing "Stu G", "G string", "Plan B"
		words = label.split()
		words_to_check = [
			s for s in words 
			if s.isalpha() and s.lower() not in ALLOWED_SINGLE_LETTERS
		]
		if words_to_check and min(len(s) for s in words_to_check) == 1:
			if verbose:
				stray_chars = [s for s in words_to_check if len(s) == 1]
				print(f"\t[SKIPPED CASE] {repr(label):<50} stray 1-letter fragment(s): {stray_chars}")
			return True

		# 3. COMPUTE UPPERCASE RATIO 
		letters = [ch for ch in label if ch.isalpha()]
		if not letters:
			return False  # No letters; let downstream filters handle it
		
		upper_count = sum(1 for ch in letters if ch.isupper())
		uppercase_ratio = upper_count / len(letters)


		# 4. SINGLE-WORD ALL-CAPS CHECK
		if len(words) == 1 and uppercase_ratio == 1.0 and len(label) <= min_meaningful_word_length:
			if label.lower() in PROTECTED_PLURALS:
				if verbose:
					print(f"\t[CASE PRESERVED] {repr(label):<55}protected plural")
				return False
			if verbose:
				print(f"\t[SKIPPED CASE] {repr(label):<50}unlisted acronym (len={len(label)} <= {min_meaningful_word_length})")
			return True
		
		# 5. MULTI-WORD / PARTIAL HIGH UPPERCASE RATIO
		if uppercase_ratio > uppercase_bound_thresh and len(label) <= min_meaningful_word_length:
			if verbose:
				print(f"\t[SKIPPED CASE] {repr(label):<50}uppercase_ratio={uppercase_ratio:.3f} > {uppercase_bound_thresh} and len={len(label) }<= {min_meaningful_word_length}")
			return True

		# 6. PASSED
		if verbose:
			if len(label) > min_meaningful_word_length:
				print(f"\t[CASE PASSED] {repr(label):<55}len={len(label)} > {min_meaningful_word_length}")
			else:
				print(f"\t[CASE PASSED] {repr(label):<55}ratio={uppercase_ratio:.3f} <= {uppercase_bound_thresh}")
		
		return False

	def should_filter_label(lemma: str) -> bool:
		"""Context-aware filtering."""
		words = lemma.lower().split()

		# if all(w in IRRELEVANT_NAMES for w in words):
		if lemma.lower() in IRRELEVANT_NAMES:
			return True

		# Filter generic two-word echelons and temporal noise (numeric OR spelled-out) ──
		# Drops: "First Division", "First Battalion", "1st Div", "79th Division", "53rd Infantry", "19th-century", "18th cent."
		# Keeps: "First Infantry Division", "First Infantry Brigade", "55th Infantry Brigade"
		if (
			GENERIC_ECHELON_RE.match(lemma.strip())
			or TEMPORAL_NOISE_RE.search(lemma.strip())
			or METADATA_DIMENSION_RE.match(lemma.strip())
			or _WORD_ORDINAL_RE.match(lemma.strip())
		):
			return True

		# Rule 2: Single-word generic terms
		if len(words) == 1:
			word = words[0]
			all_generic = (
				GENERIC_PEOPLE_WORDS | GENERIC_FAMILY_WORDS | 
				GENERIC_TECH_WORDS | GENERIC_METADATA_WORDS |
				TIME_UNITS
			)
			return word in all_generic
		
		# Rule 3: Quantified numbers + nouns (people and time durations)
		if len(words) == 2:
			first_word = words[0]
			second_word = words[1]
			
			is_number = (
				first_word.isdigit() 
				or first_word in NUMBER_WORDS
			)

			if is_number:
				# ── [ADD HERE]: Filter durations ("three years", "14 months", "1 day") ──
				if second_word in TIME_UNITS:
					return True

				# Filter quantified people ("three men", "two women", "four soldiers")
				is_generic_person = (
					second_word in QUANTIFIED_PEOPLE_WORDS 
					or second_word in GENERIC_FAMILY_WORDS
				)
				if is_generic_person:
					return True
		
		# Rule 4: Multi-word compounds - keep if has specific words
		all_generic = (
			GENERIC_PEOPLE_WORDS 
			| GENERIC_FAMILY_WORDS 
			| GENERIC_TECH_WORDS 
			| GENERIC_METADATA_WORDS 
		)
		
		generic_count = sum(1 for w in words if w in all_generic)
		
		# All words generic → Remove
		if generic_count == len(words):
			return True
		
		# Has specific words → Keep
		return False

	def _extract_geopolitical_entities(
		text: str, 
		verbose: bool = False
	) -> dict | None:
		"""
		Extract geopolitical entities using spaCy NER with contextual signals.

		Design goals (historical-image keyword pipeline):
			1. Strong filtering of pure geographic labels (places, rivers, fronts, etc.).
			2. Minimal false positives on historical / military / organizational phrases.
			3. Clear distinction between:
					- full-span geo entities: the whole label is a location
					- embedded geo entities: a place appears inside a larger phrase
					- ORG-contained geo entities: a place appears inside an organization
			4. Early protection for known safe patterns (ships, military terms,
				theatres, acronyms, etc.).
			5. Multi-word labels are considered strong geographic noise only when
				the geographic entity spans the entire label.

		Returns
		-------
		None
				The label is explicitly protected → caller must KEEP it.

		dict
				{
						"entities": set[str],
						"is_full_span": bool,
						"is_embedded_only": bool,
						"has_strong_geo": bool,
						"reason": str
				}

		Notes
		-----
		For single-word labels:
				GPE / LOC / NORP → strong geographic signal.

		For multi-word labels:
				Only a full-span GPE / LOC → strong geographic signal.

		Therefore, an embedded geographic entity such as:

				"Hastings plant"
				"Battle of Cantigny"
				"Washington Elm"
				"Alpine soldiers"

		does NOT automatically cause the complete label to be removed.

		Organization names such as:

				"Boy Scouts of America"
				"Locomobile Co. of America"
				"Aero Club of America"

		are not analyzed with an "of <Place>" regex fallback. This prevents
		"America" from being incorrectly manufactured as a geographic entity.
		"""
		global _SPACY_CACHE, _CACHE_DIRTY

		# ==================================================================
		# 0. EARLY PROTECTION
		# ==================================================================
		# These patterns are known to be semantically meaningful in the
		# historical-image keyword pipeline and must not be treated as
		# geographic noise.
		# ==================================================================
		if WW_THEATRE_PHRASES.match(text):
			if verbose:
				print(f"\t[PRESERVED] {repr(text):<55} WW theatre/front phrase")
			return None

		if text.lower() in PROTECTED_PHRASES:
			if verbose:
				print(f"\t[PRESERVED] {repr(text):<55} military protected phrase")
			return None

		if COUNTRY_MODIFIERS.match(text):
			if verbose:
				print(f"\t[PRESERVED] {repr(text):<55} country modifier (U.S./U.K./…)")
			return None

		if SHIP_PREFIXES.match(text):
			if verbose:
				print(f"\t[PRESERVED] {repr(text):<55} ship prefix (USS/HMS/SS)")
			return None

		# ==================================================================
		# 0b. EARLY ACRONYM PROTECTION
		# ==================================================================
		# Normalize incoming text by stripping spaces and non-alphanumeric chars
		# so "D.S.C.", "D.S.C", "DSC", "U.S.M.C." all match in O(1) time.
		# ==================================================================
		clean_text_key = re.sub(r"[^A-Za-z0-9]", "", text.strip()).upper()
		if clean_text_key in ALLOWED_ACRONYMS:
			if verbose:
				print(f"\t[PRESERVED] {repr(text):<55} allowed acronym ({clean_text_key})")
			return None

		# ==================================================================
		# 1. Check Global In-Memory Cache
		# ==================================================================
		cache_key = text.lower().strip()

		if cache_key in _SPACY_CACHE:
			if verbose:
				print(f"\t[CACHE HIT] {repr(text)}")

			return _SPACY_CACHE[cache_key]

		# ==================================================================
		# 2. SPAcy AVAILABILITY
		# ==================================================================
		if nlp_spacy is None:
			if verbose:
				print(
					f"\t[spaCy NER] model not loaded → empty result"
				)

			empty = {
				"entities": set(),
				"is_full_span": False,
				"is_embedded_only": False,
				"has_strong_geo": False,
				"reason": "spaCy not loaded"
			}

			_SPACY_CACHE[cache_key] = empty

			return empty

		# ==================================================================
		# 3. DETERMINE TARGET ENTITY TYPES
		# ==================================================================
		# Single-word labels:
		#     GPE + LOC + NORP
		#
		# Multi-word labels:
		#     GPE + LOC
		#
		# NORP is intentionally excluded from multi-word labels so that
		# semantically useful phrases such as:
		#
		#     American Soldiers
		#     Alpine soldiers
		#
		# are not rejected merely because spaCy identifies a nationality
		# or adjective.
		# ==================================================================
		GEO_LABELS = {"GPE", "LOC"}
		NORP_LABELS = {"NORP"}

		is_single_word = len(text.strip().split()) == 1

		target_labels = (
			GEO_LABELS | NORP_LABELS
			if is_single_word
			else GEO_LABELS
		)

		if verbose:
			print(
				f"\t[spaCy NER] input={repr(text)}  "
				f"single_word={is_single_word}  "
				f"target_labels={sorted(target_labels)}"
			)

		# ==================================================================
		# 4. RUN SPACY NER
		# ==================================================================
		doc = nlp_spacy(text)

		# ==================================================================
		# 5. COLLECT DIRECT GEO ENTITIES
		# ==================================================================
		direct_spans = [
			ent
			for ent in doc.ents
			if ent.label_ in target_labels
		]

		direct_texts = {
			ent.text
			for ent in direct_spans
		}

		if verbose and direct_spans:
			print(
				f"\t[spaCy NER] direct entities "
				f"({len(direct_spans)}):"
			)

			for ent in direct_spans:
				print(
					f"\t\t\t├─ {ent.text!r:30} → {ent.label_} "
					f"[tokens {ent.start}:{ent.end}]"
				)

		# ==================================================================
		# 6. DETECT FULL-SPAN GEOGRAPHIC ENTITY
		# ==================================================================
		# Critical distinction.
		#
		# Example:
		#
		#     "North Sea"
		#         └───────── LOC
		#
		#     "Hastings plant"
		#         └────── GPE
		#
		# Only the first case is a full-span geo.
		# ==================================================================
		full_span_entities = [
			ent
			for ent in direct_spans
			if ent.start == 0 and ent.end == len(doc)
		]

		geo_token_indices = {
			idx
			for ent in direct_spans
			for idx in range(ent.start, ent.end)
		}
		content_token_indices = {
			tok.i
			for tok in doc
			if not tok.is_punct and not tok.is_space and tok.lower_ not in {"and", "or", "&"}
		}

		is_full_span = bool(full_span_entities) or (
			bool(direct_spans)
			and bool(content_token_indices)
			and content_token_indices.issubset(geo_token_indices)
		)

		if verbose and is_full_span:
			for ent in (full_span_entities or direct_spans):
				print(f"\t[spaCy NER] FULL-SPAN GEO →  {ent.text!r} ({ent.label_})")

		# ==================================================================
		# 7. IDENTIFY GEO ENTITIES EMBEDDED INSIDE ORG SPANS
		# ==================================================================
		# We deliberately DO NOT use an "of <Place>" regex here.
		#
		# spaCy's explicit ORG + GPE/LOC annotations are enough to identify
		# actual nested geographic entities without manufacturing false
		# positives.
		#
		# Example:
		#
		#     Boy Scouts of America
		#     └────────────── ORG
		#
		# "America" must NOT be extracted merely because it follows "of".
		# ==================================================================

		org_spans = [
			ent
			for ent in doc.ents
			if ent.label_ == "ORG"
		]

		embedded = set()

		if verbose and org_spans:
			print(
				f"\t[spaCy NER] examining "
				f"{len(org_spans)} ORG span(s) for nested geo…"
			)

		for geo in direct_spans:
			for org in org_spans:
				if geo.start >= org.start and geo.end <= org.end:
					embedded.add(geo.text)
					if verbose:
						print(
							f"\t\t\t✓ geo inside ORG: "
							f"{geo.text!r} ({geo.label_}) "
							f"inside {org.text!r}"
						)
					break

		# ==================================================================
		# 8. CLASSIFY EMBEDDED GEO
		# ==================================================================
		# geo entity is embedded whenever it does not cover entire input label.
		#
		# ORG-specific `embedded` set is retained separately because it
		# is useful diagnostic information.
		# ==================================================================
		is_embedded_only = bool(direct_spans) and not is_full_span

		# ==================================================================
		# 9. STRONG GEO DECISION
		# ==================================================================
		# Single-word:
		#     Any GPE / LOC / NORP → strong.
		#
		# Multi-word:
		#     ONLY a full-span GPE / LOC → strong.
		#
		# This prevents false removal of labels such as:
		#
		#     Hastings plant
		#     Battle of Cantigny
		#     Washington Elm
		#     Alpine soldiers
		#
		# while still removing:
		#
		#     Boston Common
		#     North Sea
		#     Hudson River
		#
		# when spaCy identifies those entire phrases as LOC.
		# ==================================================================
		has_strong_geo = bool(direct_spans) if is_single_word else is_full_span

		# ==================================================================
		# 9b. Domain-aware override for known full-span false positives
		# ==================================================================
		is_fp_override = False
		if has_strong_geo and text.lower() in FULL_SPAN_FALSE_POSITIVES:
			has_strong_geo = False
			is_fp_override = True
			reason = "full-span false positive (domain exception)"
			if verbose:
				print(
					f"\t[spaCy NER] OVERRIDE → {repr(text)} treated as non-geo "
					f"(domain exception)"
				)

		# ==================================================================
		# 10. REASON
		# ==================================================================
		if is_fp_override:
			pass
		elif is_full_span:
			reason = "full-span geo"
		elif is_single_word and direct_spans:
			reason = "single-word geo/NORP"
		elif embedded:
			reason = "embedded geo (inside ORG)"
		elif direct_spans:
			reason = "partial geo (not full-span)"
		else:
			reason = "no significant geo"

		# ==================================================================
		# 11. ASSEMBLE RESULT
		# ==================================================================
		result = {
			"entities": direct_texts,
			"is_full_span": is_full_span,
			"is_embedded_only": is_embedded_only,
			"has_strong_geo": has_strong_geo,
			"reason": reason
		}

		# ==================================================================
		# 12. CACHE & RETURN
		# ==================================================================

		if verbose:
			print(
				f"\t[spaCy NER] FINAL → "
				f"entities={direct_texts or '{}'}  "
				f"full_span={is_full_span}  "
				f"embedded_only={is_embedded_only}  "
				f"strong={has_strong_geo}  "
				f"reason={reason}"
			)

		_SPACY_CACHE[cache_key] = result
		_CACHE_DIRTY = True  # Flag that we have new data to save
		return result

	def is_color_descriptor(lemma: str) -> bool:
		# ──────────────────────────────────────────────────────────────────
		# Step 0: Normalize and tokenize
		# ──────────────────────────────────────────────────────────────────
		# Lowercase the entire label and split on whitespace.
		# Example: "Dark Sea Grey" → ["dark", "sea", "grey"]
		words = lemma.lower().split()
		# Guard against empty strings or whitespace-only input.
		# Without this, words[-1] would raise an IndexError.
		if not words:
				return False  # nothing to evaluate → keep the label
		# ──────────────────────────────────────────────────────────────────
		# Step 1: Single-word check
		# ──────────────────────────────────────────────────────────────────
		# A single word is a "pure color" only if it appears in the safe
		# COLORS set (red, blue, black, drab, slate, …).
		#
		# This intentionally does NOT include AMBIGUOUS_COLORS here, because
		# a standalone word like "sky" or "sea" is almost certainly an object,
		# not a color.
		#
		#   "blue"   → in COLORS        → True  (filter)
		#   "sky"    → NOT in COLORS    → False (keep)
		#   "olive"  → NOT in COLORS    → False (keep)
		if len(words) == 1:
				return words[0] in COLORS
		# ──────────────────────────────────────────────────────────────────
		# Step 2: Positional disambiguation of ambiguous color words
		# ──────────────────────────────────────────────────────────────────
		# AMBIGUOUS_COLORS contains words that can be EITHER a color modifier
		# OR a physical object, depending on position:
		#
		#   AMBIGUOUS_COLORS = {"sky", "sea", "ocean", "olive", "neutral", "gull"}
		#
		# English syntax rule:
		#   • If the ambiguous word comes BEFORE the base color, it is a
		#     color modifier:  "Sky Blue", "Sea Grey", "Olive Drab"
		#   • If the ambiguous word comes LAST, it is the object being
		#     described:       "blue sky", "grey sea", "green olive"
		#
		# We enforce this by REMOVING the last word of the phrase from the
		# ambiguous set. If the last word is "sky", then "sky" is no longer
		# recognized as a valid color component, so the phrase fails the
		# "all words must be color-related" check below.
		#
		#   "Sky Blue"  → last word is "blue"  → "sky" stays in the set  → color
		#   "blue sky"  → last word is "sky"   → "sky" removed from set  → object
		effective_ambiguous = AMBIGUOUS_COLORS - {words[-1]}
		# ──────────────────────────────────────────────────────────────────
		# Step 3: Build the two reference sets for this phrase
		# ──────────────────────────────────────────────────────────────────
		# all_colors: the union of safe base colors and the positionally-
		# validated ambiguous colors. Used to check "does this phrase
		# contain at least one actual color?"
		#
		#   Example: COLORS ∪ {"sky", "sea", "olive"} (minus last word)
		all_colors = COLORS | effective_ambiguous
		# allowed_words: the complete vocabulary of words that may appear
		# in a pure color descriptor. This is the superset used for the
		# "every word must be color-related" check.
		#
		#   COLORS           → "red", "blue", "black", "drab", …
		#   effective_ambig  → "sky", "sea", "olive" (positional)
		#   COLOR_MODIFIERS  → "dark", "light", "gloss", "matte", …
		#   COLOR_NOUNS      → "paint", "finish", "scheme", "color", …
		allowed_words = all_colors | COLOR_MODIFIERS | COLOR_NOUNS
		# ──────────────────────────────────────────────────────────────────
		# Step 4: Two-condition decision
		# ──────────────────────────────────────────────────────────────────
		# Condition A: The phrase must contain AT LEAST ONE actual color.
		# Without this, a phrase like "gloss finish" (all modifiers/nouns,
		# no color) would incorrectly pass the "all words allowed" check.
		#
		#   "dark green"       → "green" ∈ all_colors  → True
		#   "gloss black"      → "black" ∈ all_colors  → True
		#   "gloss finish"     → no color present      → False (keep)
		has_color = any(w in all_colors for w in words)
		# Condition B: EVERY word in the phrase must belong to the allowed
		# vocabulary. If even one word is outside (e.g. "tank", "plane",
		# "velvet", "stars", "diamond"), the phrase describes an object,
		# not a pure color.
		#
		#   "dark sea grey"    → all words allowed     → True  (filter)
		#   "olive drab paint" → all words allowed     → True  (filter)
		#   "blue sky"         → "sky" not allowed*    → False (keep)
		#   "medium tank"      → "tank" not allowed    → False (keep)
		#   "black velvet"     → "velvet" not allowed  → False (keep)
		#
		#   * "sky" was removed from effective_ambiguous in Step 2
		#     because it is the last word.
		all_valid = all(w in allowed_words for w in words)
		# Both conditions must be satisfied simultaneously:
		#   • There IS a color present          (has_color)
		#   • There is NOTHING ELSE present     (all_valid)
		#
		# If either fails, the label is not a pure color descriptor
		# and the function returns False (meaning: keep the label).
		return has_color and all_valid

	def is_stopword(phrase: str, verbose: bool = False) -> bool:
		phrase_lower = phrase.lower().strip()
		
		# Replace word-to-word hyphens with spaces (e.g. 'African-American' -> 'african american')
		clean_phrase = re.sub(r'(?<=[a-z])-(?=[a-z])', ' ', phrase_lower)
		words = clean_phrase.split()

		if not words:
			return False

		# Ship designations (e.g., 'U.S.S. Missouri', 'U.S.S. North Carolina', 'HMS Hood', 'S.S. Normandie')
		# are named vessels, not geographic references (while 'U.S.S.R.' has no space and is still filtered).
		if SHIP_PREFIXES.match(phrase_lower):
			return False

		# Helper: checks if term or its morphological singular is in GEOGRAPHIC_REFERENCES
		def is_in_geo(term: str) -> bool:
			if term in GEOGRAPHIC_REFERENCES or term in US_STATE_CODES:
				return True
			if term.startswith('st ') and ('st. ' + term[3:]) in GEOGRAPHIC_REFERENCES:
				return True
			if term.startswith('st. ') and ('st ' + term[4:]) in GEOGRAPHIC_REFERENCES:
				return True
			# If plural (avoid dotted acronyms/abbreviations like 'u.s.s' -> 'u.s.'), test morphological singulars
			if '.' not in term and len(term) > 3 and term.endswith('s') and not term.endswith('ss'):
				if term[:-1] in GEOGRAPHIC_REFERENCES:  # 'americans' -> 'american', 'russians' -> 'russian'
					return True
				if term.endswith('ies') and len(term) > 4 and (term[:-3] + 'y') in GEOGRAPHIC_REFERENCES:
					return True
				if term.endswith('es') and len(term) > 3 and term[:-2] in GEOGRAPHIC_REFERENCES:
					return True
			return False

		def is_geo_location(text: str) -> bool:
			t = text.lower().strip()
			if is_in_geo(t):
				return True
			if '/' in t and not any(ch.isdigit() for ch in t):
				slash_parts = [p.strip(",. ") for p in t.split('/') if p.strip(",. ")]
				if len(slash_parts) >= 2 and all(is_geo_location(p) for p in slash_parts):
					return True
			if ',' in t:
				parts = [p.strip() for p in t.split(',') if p.strip()]
				if len(parts) == 2:
					prefix, suffix = parts[0], parts[1].rstrip('.')
					if (is_in_geo(suffix) and is_in_geo(prefix)) or (suffix in US_STATE_CODES and len(prefix) >= 3):
						return True
				if len(parts) >= 2 and all(is_geo_location(p) for p in parts):
					return True
			tokens = [w.strip(",;") for w in t.split() if w.strip(",;")]
			n_tok = len(tokens)
			if n_tok >= 2:
				# Partition tokens into 1+ contiguous spans that each resolve to a geographic reference
				# (handles multi-part combinations like "St. Giles Normandy France")
				dp = [False] * (n_tok + 1)
				dp[0] = True
				for i in range(1, n_tok + 1):
					for j in range(i):
						if dp[j]:
							span = " ".join(tokens[j:i])
							span_stripped = span.strip(",. ")
							if is_in_geo(span) or (span_stripped and is_in_geo(span_stripped)):
								dp[i] = True
								break
				if dp[n_tok]:
					return True
			return False

		# 1. Existing Stopwords check
		if all(word in STOPWORDS for word in words) or phrase_lower in STOPWORDS or clean_phrase in STOPWORDS:
			if verbose:
				print(f"\t[SKIPPED] {phrase!r:<55}stopword")
			return True

		# 2. Direct / Multi-word / Comma-separated geographic location match (e.g. 'Americans', 'Rome Italy', 'Blanco, TX')
		if is_geo_location(phrase_lower) or is_geo_location(clean_phrase):
			if verbose:
				print(f"\t[SKIPPED] {phrase!r:<55}geographic reference / demonym")
			return True

		# 3. Geographic reference combined with a year/decade
		# e.g., 'Pittsburgh 1910', 'Pittsburgh, 1910', 'Paris circa 1944', '1910 Pittsburgh', 'Ostia, Italy 1944'
		_GEO_YEAR_PATTERN = re.compile(
			r'^(?:c\.\s*|circa\s+)?(?:1[4-9]|20)\d{2}(?:s|\'s)?(?:[-–](?:1[4-9]|20)?\d{2})?$',
			re.IGNORECASE
		)
		if len(words) >= 2:
			# Trailing year
			for n in (1, 2):
				if len(words) > n:
					year_part = " ".join(words[-n:]).strip(",. ")
					place_part = " ".join(words[:-n]).strip(",. ")
					if _GEO_YEAR_PATTERN.match(year_part) and is_geo_location(place_part):
						if verbose:
							print(f"\t[SKIPPED] {phrase!r:<55}geographic reference with year ({year_part})")
						return True
			# Leading year
			for n in (1, 2):
				if len(words) > n:
					year_part = " ".join(words[:n]).strip(",. ")
					place_part = " ".join(words[n:]).strip(",. ")
					if _GEO_YEAR_PATTERN.match(year_part) and is_geo_location(place_part):
						if verbose:
							print(f"\t[SKIPPED] {phrase!r:<55}geographic reference with year ({year_part})")
						return True

		return False

	def is_phrasal_verb(lemma: str) -> bool:
		"""
		Detect true phrasal verbs like:
		- "take off", "put on", "look up", "turn around"
		
		NOT:
		- "congested area" (adjective + noun)
		- "military base" (adjective + noun)
		"""
		tokens = lemma.split()
		if len(tokens) != 2:  # Phrasal verbs are exactly 2 words
			return False
		
		# Common phrasal verb particles
		PARTICLES = {
			'up', 'down', 'out', 'in', 'on', 'off', 
			'away', 'back', 'over', 'around', 'through'
		}
		
		# Check if second word is a particle
		if tokens[1] not in PARTICLES:
			return False
		
		# Use POS tagging to verify first word is a verb
		pos_tags = nltk.pos_tag(tokens)
		first_word_pos = pos_tags[0][1]
		
		# First word should be a verb (VB, VBD, VBG, VBN, VBP, VBZ)
		if not first_word_pos.startswith('VB'):
			return False
		
		return True

	def normalize_label_format(raw: str, verbose: bool = False) -> str:
		"""
		Normalize LLM/VLM-generated label formatting to a canonical form.
		
		Handles:
			- Trailing caption punctuation (commas, sentence-ending periods, colons)
			- Common compound nouns ('take-off' -> 'takeoff')
			- Preserves plural acronyms ('DUKWs' stays 'DUKWs', not 'DUK Ws')
			- Splits true camelCase ('storageTank' -> 'storage Tank')
			- Splits true PascalCase ('AntiAircraft' -> 'Anti Aircraft')
			- Preserves German capitalization ('FlaK' stays 'FlaK', not 'Fla K')
			- Preserves abbreviation dots ('U.S.A.', 'R.O.T.C.') while stripping ellipses ('...')
			- Collapses whitespace
		"""
		s = raw.strip()

		# # 1. Normalize common aviation/military compound nouns before splitting hyphens
		# # Prevents them from turning into phrasal verbs ('take-off' -> 'take off' -> dropped)
		# s = re.sub(r'\btake[- ]off\b', 'takeoff', s, flags=re.IGNORECASE)
		# s = re.sub(r'\btouch[- ]down\b', 'touchdown', s, flags=re.IGNORECASE)

		# 1. Normalize compound nouns to their canonical closed form
		# Prevents vocabulary fragmentation in clustering ('take-off' vs 'takeoff')
		for pattern, replacement in CANONICAL_COMPOUNDS.items():
			s = re.sub(pattern, replacement, s, flags=re.IGNORECASE)

		# Normalize aviation shorthand 'A/C' before slashes are replaced
		s = re.sub(r'\bA/C\b', ' ', s)

		# 2. Replace separators with spaces
		s = s.replace('_', ' ')

		# Only split word-to-word hyphens (anti-aircraft -> anti aircraft)
		# But PRESERVE alphanumeric model hyphens (B-17, C-47, P-51, F-5-L, S.E-5, U-505)
		s = re.sub(r'(?<=[A-Za-z])-(?=[A-Za-z])', ' ', s)

		s = s.replace(' & ', ' and ')
		s = s.replace('@', ' ')  # National Archives @ College Park
		s = s.replace('/', ' ')

		# 3. Collapse ellipses or repeated dots (wait... done -> wait done)
		s = re.sub(r'\.{2,}', ' ', s)

		# 4. Remove sentence-ending / trailing punctuation from caption prose (e.g., "parade.", "soldiers,")
		# But PRESERVE multi-dot acronyms like "U.S.A." or "R.O.T.C."
		# If it ends with a dot but doesn't look like an acronym (has <= 1 dot), strip trailing dot
		if s.endswith('.') and s.count('.') == 1:
			s = s[:-1]

		s = s.strip(" ,;:!?\"'()[]{}")

		# 5. Split True camelCase: lowercase followed by Titlecase (storageTank -> storage Tank)
		# Requires [A-Z] to be followed by at least one lowercase letter to avoid breaking 'FlaK'
		s = re.sub(r'([a-z])([A-Z][a-z])', r'\1 \2', s)
		# 6. Split True PascalCase acronym boundaries (USAFBase -> USAF Base)
		# Requires the lowercase word to have length >= 2 to avoid breaking plural acronyms like 'DUKWs' or 'LCTs'
		s = re.sub(r'([A-Z]{2,})([A-Z][a-z]{2,})', r'\1 \2', s)

		# 7. Collapse whitespace
		s = re.sub(r'\s+', ' ', s).strip()

		if s != raw:
			if verbose:
				print(f"[NORMALIZED] {repr(raw):<55} → {repr(s)}")

		return s

	def is_quantified_plural(original_phrase: str) -> bool:
		tokens = original_phrase.lower().split()
		if len(tokens) < 2:
			return False
		
		is_number = tokens[0].isdigit() or tokens[0] in NUMBER_WORDS
		# Check for standard 's' ending OR common irregular plurals
		is_plural = tokens[1].endswith("s") or tokens[1] in {"men", "women", "children", "people"}
		
		return is_number and is_plural

	def is_adjectival(original_phrase: str) -> bool:
		"""
		Detect descriptive adjectival phrases like:
		'newly built', 'recently completed', 'partially destroyed'
		"""
		tokens = original_phrase.lower().split()
		if len(tokens) < 2:
			return False

		return tokens[0].endswith("ly")

	def is_activity_gerund(original_phrase: str) -> bool:
		phrase = original_phrase.lower()
		result = (
			" " not in phrase
			and phrase.endswith("ing")
			and phrase not in GERUND_NOUNS
		)
		return result

	def is_event_gerund(original_phrase: str) -> bool:
		"""
		Detect event phrases like:
		'flag raising', 'ship launching', 'troop landing'
		"""
		tokens = original_phrase.lower().split()
		
		return (
			len(tokens) >= 2
			and tokens[-1].endswith("ing")
			and not tokens[0].endswith("ly")  # excludes 'newly built'
		)

	def get_wordnet_pos(treebank_tag):
		"""Convert Penn Treebank POS tag to WordNet POS tag"""
		if treebank_tag.startswith('J'):
			return nltk.corpus.wordnet.ADJ
		elif treebank_tag.startswith('V'):
			return nltk.corpus.wordnet.VERB
		elif treebank_tag.startswith('N'):
			return nltk.corpus.wordnet.NOUN
		elif treebank_tag.startswith('R'):
			return nltk.corpus.wordnet.ADV
		else:
			return nltk.corpus.wordnet.NOUN  # Default to noun

	def _lemmatize_(phrase: str, verbose: bool = False) -> str:
		if is_quantified_plural(phrase):
			if verbose:
				print(f"\t[SKIPPED] {phrase!r:<55} quantified plural")
			return phrase

		if is_adjectival(phrase):
			if verbose:
				print(f"\t[PRESERVED] {phrase!r:<55} constructed with adjective")
			return phrase # "newly built", "recently completed"

		if is_activity_gerund(phrase):
			if verbose:
				print(f"\t[PRESERVED] {phrase!r:<55} activity gerund")
			return phrase  # "snowshoeing", "skiing", "fishing"

		if is_event_gerund(phrase):
			if verbose:
				print(f"\t[PRESERVED] {phrase!r:<55} event gerund")
			return phrase # "flag raising", "ship launching", "troop landing"

		tokens = phrase.split()
		pos_tags = nltk.pos_tag(tokens)
		lemmatized_tokens = list()
		protected_indices = set()

		for protected in PROTECTED_PLURALS:
			p_tokens = protected.split()
			p_len = len(p_tokens)
			for start in range(len(tokens) - p_len + 1):
				if [t.lower() for t in tokens[start:start + p_len]] == p_tokens:
					for j in range(start, start + p_len):
						protected_indices.add(j)

		for i, (token, pos) in enumerate(pos_tags):
			# ── 1. Plural Acronyms: Strip 's' and keep base acronym in uppercase ──
			# 'PBYs' -> 'PBY', 'POWs' -> 'POW', 'LCTs' -> 'LCT', 'DUKWs' -> 'DUKW'
			if re.match(r'^[A-Z]{2,}s$', token):
				lemmatized_tokens.append(token[:-1])
				continue

			# ── 2. Plural Acronym in ALL-CAPS: 'WASPS' -> 'WASP', 'POWS' -> 'POW', 'NCOS' -> 'NCO' ──
			# Guard ensures 'WAFS', 'USS', 'AWACS', and 'AMTRACS' are not accidentally truncated
			if (
				token.isupper() 
				and token.endswith('S') 
				and token not in ALLOWED_ACRONYMS 
				and token[:-1] in ALLOWED_ACRONYMS
			):
				lemmatized_tokens.append(token[:-1])
				continue

			has_multiple_caps = sum(1 for c in token if c.isupper()) >= 2
			is_abbr = token.isupper() or '.' in token or has_multiple_caps

			# only trust NNP if the word has no common-noun sense in WordNet ──
			# nltk's tagger biases toward NNP for any capitalized/isolated token,
			# so re-check against WordNet before trusting that tag.
			has_common_sense = bool(nltk.corpus.wordnet.synsets(token.lower(), pos=nltk.corpus.wordnet.NOUN))
			is_proper_noun = pos.startswith("NNP") and not has_common_sense

			# uppercase at start OR after apostrophe:
			starts_capital = bool(token) and token[0].isupper()
			has_apostrophe_capital = bool(re.search(r"['\u2019][A-Z]", token))

			if (
				is_abbr
				or token.lower() in PROTECTED_ABBREVIATIONS
				or token.lower() in PLURALE_TANTUM
				or token.lower() in PARTICIPAL_ADJECTIVES
				or i in protected_indices
				or is_proper_noun
				# or starts_capital # too aggressive
				or has_apostrophe_capital
			):
				lemmatized_tokens.append(token)  # Keep original case
			else:
				if len(tokens) > 1 and i < len(tokens) - 1:
					wordnet_pos = nltk.corpus.wordnet.NOUN
				else:
					wordnet_pos = get_wordnet_pos(pos)

				token_lower = token.lower()
				candidate = lemmatizer.lemmatize(token_lower, pos=wordnet_pos)

				# 1. Reject WordNet bug: boss→bos, pass→pas, glass→glas, grass→gras
				if token_lower.endswith("ss") and candidate == token_lower[:-1]:
					lemmatized_tokens.append(token)  # keep original
				# 2. Reject WordNet 1-letter reduction bug: as→a, us→u, ms→m, os→o
				elif len(candidate) == 1 and len(token_lower) > 1:
					lemmatized_tokens.append(token)  # keep original 'As'
				else:
					if token[:1].isupper():
						candidate = candidate[:1].upper() + candidate[1:]
					lemmatized_tokens.append(candidate)

		lemmatized_phrase = ' '.join(lemmatized_tokens)

		if verbose and lemmatized_phrase != phrase:
			print(f"[LEMMATIZED] {phrase!r:<55} → {repr(lemmatized_phrase)}")

		return lemmatized_phrase

	def _capitalization_score(text: str) -> int:
		"""Count uppercase letters to prefer 'Drum' over 'drum'."""
		return sum(1 for c in text if c.isupper())

	def _get_singular_candidates(label_lower: str) -> list[str]:
		"""
		Generates plausible morphological singular forms for a label.
		Supports:
			- Sibilant / O '-es' (trenches -> trench, heroes -> hero, boxes -> box)
			- Consonant + Y '-ies' (batteries -> battery, armies -> army)
			- Standard '-s' (seaplanes -> seaplane, bridges -> bridge)
			- Head nouns in prepositional phrases (heroes of the war -> hero of the war)
		"""
		candidates = []
		words = label_lower.split()
		
		# ── CASE 1: Standard noun / phrase ending in plural (e.g. 'trenches', 'anti aircraft guns') ──
		if label_lower.endswith('s') and not label_lower.endswith('ss'):
				# A. -ies -> -y (batteries -> battery)
				if label_lower.endswith('ies') and len(label_lower) > 4:
						candidates.append(label_lower[:-3] + 'y')
				# B. -es after sibilants (ch, sh, x, z) or 'o' (trenches -> trench, heroes -> hero, boxes -> box)
				if label_lower.endswith(('ches', 'shes', 'xes', 'zes', 'oes')) and len(label_lower) > 4:
						candidates.append(label_lower[:-2])
				# C. Standard -s stripping (seaplanes -> seaplane, bridges -> bridge, crates -> crate)
				candidates.append(label_lower[:-1])
				# D. General -es fallback (torpedoes -> torpedo)
				if label_lower.endswith('es') and len(label_lower) > 3:
						cand = label_lower[:-2]
						if cand not in candidates:
								candidates.append(cand)
		
		# ── CASE 2: Prepositional phrase with plural HEAD noun (e.g. 'heroes of the war', 'prisoners of war') ──
		if len(words) >= 3 and words[1] in {"of", "in", "de"}:
				head = words[0]
				tail = " ".join(words[1:])
				if head.endswith('s') and not head.endswith('ss'):
						head_cands = []
						if head.endswith('ies') and len(head) > 4:
								head_cands.append(head[:-3] + 'y')
						if head.endswith(('ches', 'shes', 'xes', 'zes', 'oes')) and len(head) > 4:
								head_cands.append(head[:-2])
						head_cands.append(head[:-1])
						if head.endswith('es') and len(head) > 3:
								cand = head[:-2]
								if cand not in head_cands:
										head_cands.append(cand)
						for hc in head_cands:
								candidates.append(f"{hc} {tail}")
		return candidates

	def global_corpus_harmonization(
		processed_batch: List[List[str]],
		vocab: Counter,
		col: str,
		plurale_tantum: Optional[Set[str]] = None,
		protected_plurals: Optional[Set[str]] = None,
		min_relative_singleton_drop: float = 2.0,   # Require >= 2.0% relative drop in singletons
		min_attested_merges: int = 10,              # Require >= 10 total merges
		max_allowed_occurrence_loss: float = 2.0,   # Safety guard: abort if occurrences drop by > 2%
		verbose: bool = False,
	) -> Tuple[List[List[str]], Counter, bool]:
		"""
		Perform a two-step global harmonization (attested plurals + case consensus)
		across the entire dataset vocabulary in a single unified remapping pass.

		Design Goals & Motivation:
		--------------------------
		1. Cross-Sample Plural Resolution Without Dictionary Bugs:
			Rule-based lemmatizers (like WordNet) blindly apply suffix rules, corrupting
			domain entities (e.g. 'As Pik' -> 'A Pik', 'boss' -> 'bos', 'PBYs' -> 'Pbys').
			Conversely, leaving lemmatization disabled causes artificial singleton explosion
			when different images extract 'seaplane' vs 'seaplanes', 'trench' vs 'trenches'.
			
			Solution: Corpus-Attested Plural Harmonization.
			A candidate plural 'Xs' is ONLY rewritten to 'X' if the singular 'X' was
			already independently extracted elsewhere in the dataset. Unattested terms
			and protected entities ('As Pik', 'WASP', 'boss') are 100% immune from corruption.

		2. Cross-Sample Casing Consensus:
			Different models (or prompt variants) frequently output the exact same concept
			in different casing across different images (e.g., Image A: 'locomotive',
			Image B: 'Locomotive'). This step unifies all casing variants under the single
			statistically dominant consensus representation across the corpus.

		3. Strict Total-Order Determinism (Reproducibility Guarantee):
			All dictionary iterations and consensus resolution sorts are strictly ordered:
				- Primary: Frequency count across the corpus.
				- Secondary: Singular base preference (morphological base beats plural).
				- Tertiary: Capitalization score (preserves meaningful capital letters).
				- Quaternary: Lexicographical string comparison (ASCII total order).
			Because no two strings share the same name, keys can never tie. The winner
			is 100% immune to PYTHONHASHSEED, process scheduling, or input arrival order.

		4. Unified Single-Pass Remapping:
			Chains both morphological singulars and casing consensus into a single global
			remapping table, updating all samples in `processed_batch` in one pass with
			zero order-dependence or sequential bias.

		5. Dynamic Acceptance Gate:
			Evaluates the statistical delta (relative reduction in singletons, number of
			attested merges, total occurrence conservation). Automatically adopts the
			harmonized batch if thresholds are met, or safely discards it if gains are
			negligible.

		Harmonization Categories & Examples:
		------------------------------------
		A. Plural Harmonization (Requires singular to exist in dataset):
			• Standard '-s':
					- 'seaplanes'               ──► 'seaplane'
					- 'propellers'              ──► 'Propeller'
					- 'tanks'                   ──► 'Tank'
					- 'hangars'                 ──► 'Hangar'
					- 'Locomotives'             ──► 'Locomotive'
					- 'Floatplanes'             ──► 'floatplane'
					- 'rifles'                  ──► 'rifle'
			• Sibilant & O '-es' (ch, sh, x, z, o):
					- 'trenches'                ──► 'trench'
					- 'churches'                ──► 'church'
					- 'heroes'                  ──► 'hero'
					- 'torpedoes'               ──► 'torpedo'
					- 'boxes'                   ──► 'box'
			• Consonant + Y '-ies' -> '-y':
					- 'antiquities'             ──► 'antiquity'
					- 'funeral ceremonies'      ──► 'funeral ceremony'
					- 'batteries'               ──► 'battery'
					- 'armies'                  ──► 'army'
					- 'factories'               ──► 'factory'
			• Multi-Word Phrases with Plural Heads:
					- 'Curtiss OX motors'       ──► 'Curtiss OX motor'
					- 'anti-aircraft guns'      ──► 'anti-aircraft gun'
					- 'fighter planes'          ──► 'fighter plane'
					- 'quonset huts'            ──► 'quonset hut'
					- 'passenger cars'          ──► 'passenger car'
			• Prepositional Phrases with Plural Head Noun:
					- 'heroes of the war'       ──► 'hero of the war'
					- 'prisoners of war'        ──► 'prisoner of war'

		B. Case Consensus Resolution (Four-Tier Total Order):
			• Frequency Majority Wins:
					- 'steam locomotive' (175) vs 'Steam Locomotive' (3) ──► 'steam locomotive'
					- 'aircraft' (49) vs 'Aircraft' (10)                 ──► 'aircraft'
			• Singular Base Beats Plural on Frequency Tie:
					- 'antiquity' (1) vs 'antiquities' (1)               ──► 'antiquity'
					- 'funeral ceremony' (1) vs 'funeral ceremonies' (1) ──► 'funeral ceremony'
			• Capitalization Score Tie-Breaker:
					- 'Locomotive' (63) vs 'locomotive' (63)             ──► 'Locomotive'
			• Lexicographical String Tie-Breaker:
					- Deterministic ASCII comparison ensures zero non-deterministic ties.

		C. Protected Terms (Guaranteed NOT Touched):
			• Plurale Tantum:
					- 'barracks', 'scissors', 'binoculars', 'trousers', 'archives', 'headquarters'
			• Protected Plurals:
					- 'marines', 'corps', 'united states', 'united nations', 'stables'
			• Double 's' Endings:
					- 'boss', 'grass', 'fortress', 'pass', 'wireless'
			• Unattested Plurals (No singular exists in dataset):
					- If 'howitzers' appears, but 'howitzer' was never extracted in any sample,
						'howitzers' is preserved as-is with zero blind guessing.

		Parameters:
		-----------
		processed_batch : List[List[str]]
				The list of per-sample cleaned label lists from Pass 1.
		vocab : Counter
				The global frequency counter of all labels accumulated across `processed_batch`.
		col : str, default="labels"
				The name of the label column/modality being processed (used for logging).
		plurale_tantum : Set[str], optional
				Set of nouns that only exist in plural form and must never have trailing 's' removed.
		protected_plurals : Set[str], optional
				Domain-specific plural terms that must be shielded from singularization.
		min_relative_singleton_drop : float, default=2.0
				Minimum percentage reduction in total singletons (freq=1) required to adopt Pass 2.
		min_attested_merges : int, default=10
				Minimum number of distinct plural-to-singular or casing merges required to adopt.
		max_allowed_occurrence_loss : float, default=2.0
				Safety guard: maximum allowable percentage loss of total label occurrences.
				Aborts adoption if occurrences drop beyond this threshold.
		verbose : bool, default=False
				If True, prints detailed mapping tables and comparative statistical deltas.

		Returns:
		--------
		Tuple[List[List[str]], Counter, bool]
				- final_batch: Harmonized list of sample labels (or original batch if rejected).
				- final_vocab: Updated global frequency Counter (or original vocab if rejected).
				- was_adopted: True if the dynamic gate accepted Pass 2; False otherwise.
		"""
		if plurale_tantum is None:
			plurale_tantum = set()
		if protected_plurals is None:
			protected_plurals = set()
		if not processed_batch or not vocab:
			return processed_batch, vocab, False

		# =====================================================================
		# STEP 1: Attested Plural-to-Singular Mapping (Deterministic Lookup)
		# =====================================================================
		# Build a deterministic lowercase -> surface mapping by sorting keys.
		all_vocab_lower = {k.lower(): k for k in sorted(vocab.keys())}
		plural_to_base_lower = {}

		# Iterate over sorted keys to guarantee deterministic candidate assignment
		for label_lower in sorted(all_vocab_lower.keys()):
			if (
				label_lower not in plurale_tantum
				and label_lower not in protected_plurals
			):
				# Check all plausible morphological singulars in priority order
				for singular_candidate in _get_singular_candidates(label_lower):
					# CRITICAL GUARD: Only merge if the singular ACTUALLY exists in the corpus!
					if singular_candidate in all_vocab_lower and singular_candidate != label_lower:
						plural_to_base_lower[label_lower] = singular_candidate
						break  # Found the attested singular; stop checking candidates

		# =====================================================================
		# STEP 2: Case Consensus & Concept Aggregation (Total-Order Resolution)
		# =====================================================================
		# Group all raw variants under their canonical base concept:
		# e.g., 'Locomotive', 'locomotive', and 'Locomotives' all pool their counts
		canonical_clusters = defaultdict(lambda: Counter())
		for raw_label in sorted(vocab.keys()):
			count = vocab[raw_label]
			lower_k = raw_label.lower()
			# Route attested plurals to their singular base concept
			canonical_base = plural_to_base_lower.get(lower_k, lower_k)
			canonical_clusters[canonical_base][raw_label] += count

		# Determine the consensus winner for each concept using a strict 4-tier total order:
		# 1. Total Frequency: higher occurrence wins (e.g. 100 vs 1).
		# 2. Singular Preference: base concept beats plural if frequencies tie (antiquity > antiquities).
		# 3. Capitalization Score: prefer proper capitalization ('Locomotive' > 'locomotive').
		# 4. Lexicographical String: deterministic ASCII tie-breaker prevents hash-order flips.
		remapping_table = {}
		plural_merge_count = 0
		case_merge_count = 0

		for canonical_base in sorted(canonical_clusters.keys()):
			variant_counts = canonical_clusters[canonical_base]

			sorted_variants = sorted(
				variant_counts.items(),
				key=lambda item: (
					item[1],                                   # 1. Frequency count (highest wins)
					item[0].lower() == canonical_base,         # 2. Prefer singular base over plural
					_capitalization_score(item[0]),            # 3. Prefer capitalized variant
					item[0]                                    # 4. Total-order tie-breaker
				),
				reverse=True
			)

			winner_cased = sorted_variants[0][0]
			for variant, _ in sorted_variants:
				if variant != winner_cased:
					remapping_table[variant] = winner_cased
					# Track merge types for diagnostics
					if variant.lower() != winner_cased.lower():
						plural_merge_count += 1
					else:
						case_merge_count += 1

		if not remapping_table:
			if verbose:
				print(f"\n[GLOBAL HARMONIZATION] No plural or casing variants to merge for '{col}'.")
			return processed_batch, vocab, False

		# =====================================================================
		# STEP 3: Remap Batch & Calculate Candidate Vocab
		# =====================================================================
		candidate_batch = []
		candidate_vocab = Counter()

		for sample_labels in processed_batch:
			if not sample_labels:
				candidate_batch.append(sample_labels)
				continue

			# Remap and deduplicate within sample while strictly preserving first-occurrence order
			seen_lower = set()
			remapped_sample = []
			for lbl in sample_labels:
				target = remapping_table.get(lbl, lbl)
				if target.lower() not in seen_lower:
					seen_lower.add(target.lower())
					remapped_sample.append(target)

			candidate_batch.append(remapped_sample)
			candidate_vocab.update(remapped_sample)

		# =====================================================================
		# STEP 4: Statistical Delta & Dynamic Acceptance Gate
		# =====================================================================
		old_unique = len(vocab)
		old_singletons = sum(1 for c in vocab.values() if c == 1)
		old_occurrences = sum(vocab.values())
		old_rate = (old_singletons / old_unique * 100) if old_unique > 0 else 0.0

		new_unique = len(candidate_vocab)
		new_singletons = sum(1 for c in candidate_vocab.values() if c == 1)
		new_occurrences = sum(candidate_vocab.values())
		new_rate = (new_singletons / new_unique * 100) if new_unique > 0 else 0.0

		singleton_delta = old_singletons - new_singletons
		rel_singleton_drop = (singleton_delta / old_singletons * 100) if old_singletons > 0 else 0.0
		occurrence_loss = ((old_occurrences - new_occurrences) / old_occurrences * 100) if old_occurrences > 0 else 0.0
		total_merges = len(remapping_table)

		is_adopted = (
			total_merges >= min_attested_merges
			and rel_singleton_drop >= min_relative_singleton_drop
			and occurrence_loss <= max_allowed_occurrence_loss
		)

		if is_adopted:
			final_batch = candidate_batch
			final_vocab = candidate_vocab
			decision_msg = f"[ADOPTED] (Singletons reduced by {singleton_delta:,} / -{rel_singleton_drop:.2f}%)"
		else:
			final_batch = processed_batch
			final_vocab = vocab
			decision_msg = f"[REJECTED] (Statistical gain below threshold or guard triggered)"

		if verbose:
			print("=" * 65)
			print(f"📊 TWO-STEP GLOBAL HARMONIZATION ANALYSIS ({col})")
			print(f"  ├─ min_relative_singleton_drop : {min_relative_singleton_drop}")
			print(f"  ├─ min_attested_merges         : {min_attested_merges}")
			print(f"  ├─ max_allowed_occurrence_loss : {max_allowed_occurrence_loss}")
			print(f"  ├─ Attested Plural Merges      : {plural_merge_count:,}")
			print(f"  ├─ Case Consensus Merges       : {case_merge_count:,}")
			print(f"  ├─ Total Remapped Pairs        : {total_merges:,}")
			print(f"  ├─ Unique Labels               : {old_unique:,} → {new_unique:,} ({new_unique - old_unique:+,})")
			print(f"  ├─ Singletons (freq=1)         : {old_singletons:,} → {new_singletons:,} (-{singleton_delta:,})")
			print(f"  ├─ Singleton Rate              : {old_rate:.2f}% → {new_rate:.2f}% ({new_rate - old_rate:+.2f}% pts)")
			print(f"  ├─ Total Occurrences           : {old_occurrences:,} → {new_occurrences:,} (loss: {occurrence_loss:.2f}%)")
			print(f"  └─ {decision_msg}")
			print("=" * 65)

		return final_batch, final_vocab, is_adopted

	processed_batch = list()
	vocab = Counter()
	for idx, labels in enumerate(labels_list):
		t0 = time.time()

		if labels is None:
			processed_batch.append(None)
			continue

		if isinstance(labels, float) and math.isnan(labels):
			processed_batch.append(None)
			continue

		# labels must be list:
		if not isinstance(labels, list):
			# raise ValueError(f"labels must be list, got {type(labels)} {labels}")
			# use eval for str to list conversion:
			try:
				labels = ast.literal_eval(labels)
			except Exception as e:
				print(f"Failed to convert {labels} to list: {e}")
				raise e

		if verbose:
			print(f"\n[Sample{idx+1:9d}/{len(labels_list)}] {labels}")

		# 1. Standardization: Ensure we have a list of strings
		current_items = list()
		if labels is None:
			if verbose:
				print(f"  → None detected, appending None to output")
			processed_batch.append(None)
			continue
		elif isinstance(labels, list):
			current_items = labels
		elif isinstance(labels, str):
			if verbose:
				print(f"  → String detected, attempting to parse...")
			try:
				parsed = ast.literal_eval(labels)
				if isinstance(parsed, list):
					current_items = parsed
					if verbose:
						print(f"  → Successfully parsed to list with {len(current_items)} items")
				else:
					current_items = [str(parsed)]
					if verbose:
						print(f"  → Parsed to non-list type ({type(parsed)}), wrapping in list")
			except Exception as e:
				current_items = [labels] # Fallback for non-list strings
				if verbose:
					print(f"  → Parse failed ({type(e).__name__}), treating as single-item list")
		else:
			# Numeric or other types
			current_items = [str(labels)]
			if verbose:
				print(f"  → Non-standard type ({type(labels)}), converting to string and wrapping")

		current_items = filter_digits(
			keywords=current_items,
			approach=digit_filtering,
			verbose=verbose,
		)

		clean_dict_per_sample = dict()
		for item_idx, item in enumerate(current_items):
			if verbose:
				print(f"[{item_idx+1}/{len(current_items)}] {repr(item)}")
			
			if not item:
				if verbose:
					print(f"\t[SKIPPED] Empty/false")
				continue
			
			# Capture the raw string
			original = str(item).strip()

			# Create the "Logic String" (Preserves Case)
			original_cleaned = original.strip('"').strip("'").strip('()').strip('[]')
			original_cleaned = ' '.join(original_cleaned.split())

			if apply_normalization:
				original_cleaned = normalize_label_format(original_cleaned, verbose=verbose)
			
			if is_stopword(phrase=original_cleaned, verbose=verbose):
				continue

			if nlp_spacy is not None:
				ner_input = (
					original_cleaned.title()
					if original_cleaned.isupper()
					else original_cleaned
				)
				geo_result = _extract_geopolitical_entities(
					ner_input,
					verbose=verbose
				)
				if geo_result is not None and geo_result["has_strong_geo"]:
					if verbose:
						print(f"\t[SKIPPED] {ner_input!r:<55}{geo_result} (GPE/LOC/NORP)")
					continue

			if apply_lemmatization:
				lemma = _lemmatize_(phrase=original_cleaned, verbose=verbose)
			else:
				lemma = original_cleaned

			is_short_designation = any(c.isdigit() for c in lemma) and MILITARY_DESIGNATION_RE.search(lemma)
			if len(lemma) < min_kw_ch_length and not is_short_designation:
				if verbose:
					print(f"\t[SKIPPED] {lemma!r:<55}(len={len(lemma)} < {min_kw_ch_length})")
				continue

			if len(lemma.split()) > max_kw_word_length:
				if verbose:
					print(f"\t[SKIPPED] {lemma!r:<55}(len={len(lemma.split())} > {max_kw_word_length})")
				continue

			if should_skip_by_case(
				label=lemma,
				uppercase_bound_thresh=0.75,
				verbose=verbose,
			):
				continue

			if is_phrasal_verb(lemma):
				if verbose:
					print(f"\t[SKIPPED] {lemma!r:<55}phrasal verb")
				continue

			if is_stopword(phrase=lemma, verbose=verbose):
				continue

			# Exclude pure color descriptors
			if is_color_descriptor(lemma):
				if verbose:
					print(f"\t[SKIPPED] {lemma!r:<55}pure color descriptor")
				continue

			lemma_tokens = lemma.lower().split()
			if lemma_tokens and lemma_tokens[0] in HONORIFICS:
				if verbose:
					print(f"\t[SKIPPED] {lemma!r:<55}honorific")
				continue

			# Exclude "black and white" specifically
			if lemma.lower() in IMAGE_DESCRIPTORS:
				if verbose:
					print(f"\t[SKIPPED] {lemma!r:<55}image descriptor")
				continue

			if lemma.lower() in ORDINALS or _WORD_ORDINAL_RE.match(lemma.strip()):
				if verbose:
					print(f"\t[SKIPPED] {lemma!r:<55}ordinal")
				continue

			if should_filter_label(lemma):
				if verbose:
					print(f"\t[SKIPPED] {lemma!r:<55}generic label")
				continue

			# only No. NNNNN ex) No. X1657 or No. 1657
			if re.match(r"^No\.\s\w+$", lemma, re.IGNORECASE):
				if verbose:
					print(f"\t[SKIPPED] {lemma!r:<55}Only No. NNNNN")
				continue

			if METADATA_DIMENSION_RE.match(lemma):
				if verbose:
					print(f"\t[SKIPPED] {lemma!r:<55}dimension/measurement")
				continue

			lemma_key = lemma.lower().strip()

			# 1. EXACT CASE-INSENSITIVE MATCH
			if lemma_key in clean_dict_per_sample:
				existing = clean_dict_per_sample[lemma_key]
				# Prefer the version with MORE capitalization ('Officer Training Camp' > 'officer training camp')
				if (_capitalization_score(lemma), lemma) > (_capitalization_score(existing), existing):
					if verbose:
						print(f"\t\t[REPLACED] {repr(existing)} → {repr(lemma)} (more capitals)")
					clean_dict_per_sample[lemma_key] = lemma
				else:
					if verbose:
						print(f"\t[SKIPPED] {lemma!r:<55}duplicate of {repr(existing)}")
				continue

			# SINGULAR / PLURAL WITHIN-SAMPLE COLLAPSING
			# 2A: Plural arrives, but singular is ALREADY stored 
			# (e.g. current is 'Locomotives', 'locomotive' is stored)

			if (
				lemma_key.endswith('s') 
				and not lemma_key.endswith('ss') 
				and lemma_key not in PLURALE_TANTUM 
				and lemma_key not in PROTECTED_PLURALS
			):
				singular_key = lemma_key[:-1]
				if singular_key in clean_dict_per_sample:
					if verbose:
						print(f"\t[SKIPPED] {lemma!r:<55}plural duplicate of {repr(clean_dict_per_sample[singular_key])}")
					continue

			# 2B: Singular arrives, but plural was stored FIRST 
			# (e.g. current is 'locomotive', 'Locomotives' was stored)
			# prefer singular form, so replace the plural!
			plural_key = lemma_key + 's'
			if plural_key in clean_dict_per_sample:
				existing_plural = clean_dict_per_sample.pop(plural_key)
				if verbose:
					print(f"\t\t[REPLACED] {repr(existing_plural)} → {repr(lemma)} (prefer singular)")
				clean_dict_per_sample[lemma_key] = lemma
				continue

			# 3. NEW DISTINCT KEY
			clean_dict_per_sample[lemma_key] = lemma

		results_per_sample = (
			list(clean_dict_per_sample.values()) 
			if clean_dict_per_sample 
			else None
		)

		if results_per_sample:
			vocab.update(results_per_sample) # efficient

			# Inefficiently update the vocabulary
			# for idx, lbl in enumerate(results_per_sample):
			# 	if vocab.get(lbl):
			# 		# increment the occureance as its value
			# 		vocab[lbl] += 1
			# 	else:
			# 		vocab[lbl] = 1

		processed_batch.append(results_per_sample)
		
		if verbose and results_per_sample:
			print(f"[FINAL] {results_per_sample} {len(current_items)} → {len(results_per_sample)} (removed {len(current_items) - len(results_per_sample)})", end=" ")
			print(f"[ELAPSED] {time.time() - t0:.5f} sec")
			print('-'*150)

	if verbose:
		vocab = dict(sorted(vocab.items(), key=lambda item: item[1], reverse=True))
		total_unique = len(vocab)
		total_occurrences = sum(vocab.values())
		singletons = sum(1 for count in vocab.values() if count == 1)
		singleton_rate = (singletons / total_unique * 100) if total_unique > 0 else 0.0

		print("=" * 50)
		print(f"[POST-PROCESSED] {len(processed_batch)} samples")
		print(f"📊 DATASET STATISTICS ({col})")
		print(f"  ├─ Unique Labels       {total_unique:,}")
		print(f"  ├─ Total Occurrences   {total_occurrences:,}")
		print(f"  ├─ Singletons (freq=1) {singletons:,}")
		print(f"  └─ Singleton Rate      {singleton_rate:.2f}%")
		print(f"[TOTAL ELAPSED TIME] {time.time() - pp_st:.1f} sec")
		# print(json.dumps(vocab, indent=2))
		print("=" * 50)

	# TWO-STEP GLOBAL HARMONIZATION (Plurals + Casing)
	# 'seaplanes' → 'seaplane'
	# Locomotive vs locomotive
	if apply_global_harmonization:
		processed_batch, vocab, was_adopted = global_corpus_harmonization(
			processed_batch=processed_batch,
			vocab=vocab,
			col=col,
			plurale_tantum=PLURALE_TANTUM,
			protected_plurals=PROTECTED_PLURALS,
			min_relative_singleton_drop=2.0,
			min_attested_merges=10,
			max_allowed_occurrence_loss=2.0,
			verbose=verbose,
		)

	return processed_batch

def basic_clean(txt: str):
	# \b(?:No\.?\s+)?\d+\s+Squadron\b
	if (
		not txt
		or not isinstance(txt, str)
		# or "[sic]" in txt
	):
		return ""

	# Step 1: PROTECT real apostrophes FIRST (most important!)
	txt = re.sub(r"(\w)'(\w)", r"\1__APOSTROPHE__\2", txt)
	# This safely protects: don't → don__APOSTROPHE__t, John's → John__APOSTROPHE__s

	# Step 2: Remove known junk/phrase patterns
	junk_phrases = [
		r'Photographer: Underwood and Underwood.',
		r'The date and location of the shooting are unknown',
		r'blegen library archives',
		r'view from upstream side of ',
		r"view+\s+looking+\s+\w+\s+\w+\s+",
		r"this is a general view of ",
		r"this is a view of ",
		r"close up view of ",
		r'View from atop ',
		r"another view of ",
		r'front photograph of ',
		r'full view of ',
		r"rear view of ",
		r"front view of ",
		r"Street View of ",
		r"night view of ",
		r'partial view of ',
		r"panoramic view of ",
		r"downstream view of ",
		r'Color shots of ',
		r"\s+All+\s+are+\s+unidentified",
		r"general+\s+view+\s+\w+\s+",
		r'here is a view of ',
		r'12x18 Metal album with letters CGR.',
		r"This item includes\s\w+\s\w+\sof\s",
		r'This item is a photo depicting ',
		r'Source:\s\d+\sPalm Beach city directory',
		r"This item is a photograph depicting ",
		r"This item consists of a photograph of ",
		r'The original finding aid described this item as:',
		r"This photograph includes the following: ",
		r'Format: Digital Accession Only',
		r'Format: Slide Architect: ',
		r'Credit: U.S. Army Signal Corps',
		r"this photograph is a view of ",
		r"View of bottom, showing ",
		r"Steinheimer note",
		r'World travel.',
		r'Photo by Pvt Urbanavicius',
		r'12x18 Metal Album.',
		r'Original extended caption: ',
		r'Original caption on envelope: ',
		r"In the photo, ",
		r'Historical Miscellaneous -',
		r'\[Translated Title\]',
		r'\[Photograph by: Unknown\]',
		r'Date Month: \[Blank\]',
		r'Date Day: \[Blank\]',
		r'Date Year: \[Blank\]',
		r'Subcategory: \[BLANK\]',
		r'Subcategory: Unidentified',
		r'Category: Miscellaneous ',
		r'Category: Nicknames',
		r'Date+\s+Month:+\s+\w+',
		r'Date+\s+Day:+\s+\w+',
		r'Date+\s+Year:+\s+\w+',
		r"This is an image of ",
		r'\[blank\]',
		r'\[sic\]',
		r'\[arrow symbol\]',
		r'as seen from below',
		r'Black-and-white snapshot of ',
		r'An informal color snapshot of ',
		r'Blurry Snapshot of ',
		r'\w+ faded snapshot of ',
		r"This photograph depicts ",
		r'This is a photograph of ',
		r'Photography presents ',
		r"WBP Digitization Studio",
		r'Note on negative envelope',
		r'photo from the photo album ',
		r'All others pictured are unknown.',
		r'The digitalisat was made by the original album.',
		r'The following geographic information is associated with this record: ',
		r'The photo was taken in 1954 on a pilgrimage to World War I sites. From: James K. Monteith, Clayton, Missouri, 35th Division, 128th Field Artillery Regiment.',
		r'From an album of Lorain H. Cunningham, who served in the 129th Field Artillery during World War I and was a friend of Harry S. Truman.',
		r'From album created by Allied Reparations Committee, headed by Ambassador Edwin W\. Pauley, 1945-47\.',
		r'Snapshot of France during World War I, probably taken by\s\w+\s\w+\swho was stationed there one year.',
		r'The information about the photograph was provided by the creator of the collection, Mr. Dan Hadani',
		r'General view of p\.\s\d+\sin the photo album of the NEF with photos.',
		r'The album was probably for the Soviet superior in the NEF.',
		r'State digitization program Saxony: Postcard publisher Brück und Sohn \(digitization\)',
		r'DFG project: worldviews \(2015-2017\), record author: Deutsche Fotothek\/SLUB Dresden \(DF\)',
		r'DFG project: worldviews \(2015-2017\), record author: Deutsche Fotothek\/SLUB Dresden \(\)\)',
		r'DFG project: worldviews \(2015-2017\), record author: Deutsche Fotothek\/SLUB Dresden \(\:\)',
		r'Included in the file is a copy of ',
		r'Description: Imagery taken during the ',
		r'The original finding aid described this photograph as:',
		r'The original finding aid described this as:',
		r'The original database describes this as:',
		r'This image is one of a series of\s\d+\snegatives showing\s',
		r'This image is part of a series of \d+ images taken for the',
		r'Law Title taken from similar image in this series.',
		r'The photographer’s notes from this negative series indicate ',
		r"The photographer's notes from this negative series indicate that ",
		r'The photo is accompanied by a typescript with a description',
		r'The following information was provided by digitizing partner Fold3:',
		r'It was subsequently published in conjunction with an article.',
		r'Original photograph is in a photo album of inaugural events.',
		r'Original photograph is in oversize file.',
		r'Original photo is in oversize file.',
		r'Original photograph is filed in the oversize file.',
		r'Type: C-N \(Color Negative\) C-P \(Color Print\) ',
		r'Picture documentation (small picture slideshow) about ',
		r'Misc. shots of ',
		r'misc. scenes',
		r'Original caption: Miscellaneous',
		r'Original caption: Photograph Of ',
		r"Captured Japanese Photograph of ",
		r"The photographer's notes indicate ",
		r'This photograph is of a location in',
		r'This is a photograph from ',
		r'Photograph Relating to ',
		r"This photograph is of ",
		r'This image is part of ',
		r'This image is one of ',
		r'According to Shaffer: ',
		r'Photo album with photo',
		r'Type: BW-N \(Black and White Negative\)',
		r'Photographs from ',
		r'A+\s+photograph+\s+obtained+\s+by+\s+\w+\s+\w+\s+from film\s+\w+.',
		r'A photograph obtained by ',
		r"This photograph shows ",
		r'The photograph shows ',
		r'The photo shows ',
		r"This photo shows ",
		r'This image shows ',
		r'The image shows ',
		r"This photograph is ",
		r'Photograph Showing ',
		r'Text on the card: ',
		r'The picture shows ',
		r'The photo was taken ',
		r"View is of ",
		r'Photograph taken ',
		r'Original caption:',
		r'content description: ',
		r'Caption: ',
		r'uncaptioned ',
		r'In the picture are ',
		r'In the photograph ',
		r'This photograph of ',
		r'This Photo Of ',
		r'This image depicts ',
		r'Text on the back',
		r"A B\/W photo of ",
		r'black and white',
		r'Photographn of ',
		r'In the photo ',
		r"Photographer:; ",
		r'\[No title entered\]',
		r'\[No description entered\]',
		r'\[No caption entered\]',
		r'Original Title: ',
		r'Other Projects',
		r'Other Project ',
		r'View across ',
		r'view over ',
		r"Unknown Male",
		r"Unknown Man",
		r"Unknown Female",
		r"Unknown Woman",
		r'Pictures of ',
		r'index to ',
		r'Phot. of ',
		r'Slideshow of plastic in color',
		r'color photo',
		r'Colored photo',
		r"color copies.",
		r'in color, broad',
		r"photo in color",
		r"slide copy",
		r'Country: Unknown',
		r'Electronic ed.',
		r'press image',
		r'press photograph',
		r"Placeholder",
		r"No description",
		r'Photograph: ',
		r'Image: ',
		r'Wash. D\.C\.',
		r'File Record',
		r'Original negative.',
		r'Description: ',
		r'- Types -',
		r' - Groups - ',
		r'- Miscellaneous',
		r'Steinheimer+\s\w+\s+note',
		r"\(steinheimer+\s\w+\s\w+\s+note\).",
		r"^Unknown$", # when the whole string is exactly “Unknown”
		r"^\bPhotograph+\s+of+\s+", # Photograph of powerhouse
		r"^\bPhotographs+\s+of+\s+", # Photographs of Admiral Chester
		# r"looking+\s+upstream+\s+\w+\s+",
		# r"looking+\s+downstream+\s+\w+\s+",
	]

	for pattern in junk_phrases:
		txt = re.sub(pattern, ' ', txt, flags=re.IGNORECASE)

	# === REMOVE ARCHIVAL METADATA KEY-VALUE PAIRS (NARA/USAF style) ===
	metadata_patterns = [
		r'https?://\S+|www\.\S+', # URLs
		# r'\bCategory\s*:\s*.+?(?=\n|$)',                     # Category: Aircraft, Ground
		# r'\bSubcategory\s*:\s*.+?(?=\n|$)',                  # Subcategory: Consolidated
		# r'\bSubjects\s*:\s*.+?(?=\n|$)',                     # Subjects: BURMA & INDIA,RECREATION
		# r'\bWar Theater\s*:\s*.+?(?=\n|$)',                  # War Theater: Burma-India
		# r'\bPlace\s*:\s*.+?(?=\n|$)',                        # Place: Burma-India
		r'\bWar Theater(?: Number)?\s*:\s*.+?(?=\n|$)',      	# War Theater Number: 20
		r'\bPhoto Series\s*:\s*.+?(?=\n|$)',                 	# Photo Series: WWII
		r'\bUS Air Force Reference Number\s*:\s*[A-Z0-9]+',  	# US Air Force Reference Number: 74399AC
		r'\bReference Number\s*:\s*[A-Z0-9]+',               	# fallback
		r'\bConsolidated Subjects\s*:?\s*', 									# Consolidated Subjects:
		r'\bProperty Number\s*:?.*', 													# Property Number: X 12345 
		r'\bDFG project\s*:?\s*.*?(?:,|\.|\n|$)',
		r'\bworldviews\s*(?:\(?\d{4}-\d{4}\)?)?',
		r'^Image\s+[A-Z]\b',  # Image A (only removes "Image A", "Image B", etc.)
		r'Europeana\s+Collections\s+\d{4}(?:-\d{4})?',
		r'(?i)^Project\s+.*?\s-\s',
		r'(?i)(?:Series of |a series of |Group of |Collection of )(\d+\s*\w+)',
		r'Part of the documentary ensemble:\s\w+',
		r'History:.*?(?=\bCategory:)',					# History: 8" x 10" print received 19 Jan. 1949 from Air Historical Group, AF, 386th Bomb Group, England. Copied 9 March 1949.
		r'State:\s*[^.]+\.?', 									# State: New York.
		r'\[?\bno\.?\s+\d+(?:-\w+)*\b\]?', 			# no. 123, no. 123-125
		r'vol\.\s\d+',                          # Vol. 5,
		r'vol+\s+\d+',                          # Vol 5,
		r'issue\s\d+',													# issue 1
		r'part\s\d+',														# part 1
		r'picture\s\d+\.',											# picture 125.
		r"^\bView\sof\s", 											# View of powerhouse
		r"^\bCopy\sof\s", 											# Copy of photo
		r'(?:Neg\.|Negative)\s*#\s*\d+',           # Neg. # 6253
		r'(?:CONT|Contract)\s*#\s*\d+',            # CONT # 6715
		r'(?:Reference|Ref\.?)\s*#\s*\d+',         # Reference # 123
		r'(?:Item|Record|File)\s*#\s*\d+',         # Item # 456
		r'(?:Photo|Picture)\s*#\s*\d+',            # Photo # 789
		r"one\sof\sthe\s\w+\sphotographs\sof the\sinventory\sunit\s\d+\/\w\.",
		r"U.S.\sAir\sForce\sNumber\s\w\d+\w+",
		r'Most\s\d+\sera.',
		r"^(\d+)\s-\s",
		r'\d+-\w+-\d+\w-\d+',
		r'-\s+\w\s+thru\s\w\s-',
		r'AS\d+-\d+-\d+\s-\s',
		r"color\sphoto\s\d+",
		r'(?:^|[,\s])\+(?!\d)[A-Za-z0-9]+[.,]?', # remove +B09. but not +123
		r"\sW\.Nr\.\s\d+\s\d+\s", # W.Nr. 4920 3000
		r"\sW\.Nr\.\s\d+\s", # W.Nr. 4920
		# r'\bWWII\b',
		# r'\bWorld War II\b',
		# r'\bWW2\b',
		# r'\bWorld War 2\b',
		r'Ä\d+\/\d+(?:-\d+)?', # Ä123/456-789
		r'\s+\d+\s+gg\w+', # 123 gg123
		r'Blm\s+Sba\s+\d{8}\s+(?:[a-z]\s+)?\d{2}', # Blm Sba 12345678 a 12
		r'Pix made about \d+', # Pix made about 1945
		r'written in pencil \w+[\s-]\d+', # Written in pencil D 61, Written in pencil 38-22
		# r'(?i)\b\d{1,2}\s+(?:Jan(?:uary|.)?|Feb(?:ruary|.)?|Mar(?:ch|.)?|Apr(?:il|.)?|May|Jun(?:e|.)?|Jul(?:y|.)?|Aug(?:ust|.)?|Sep(?:tember|.)?|Oct(?:ober|.)?|Nov(?:ember|.)?|Dec(?:ember|.)?)\s+\d{4}\b', # 15 November 1945
		r'(?:^|["\s]|\.\s)(?!This|That)[A-Z]\w+\s+\w+\s+photo showing', # "John Smith photo showing", "This striking photo showing", "This is a photo showing", "Color matted photo showing", "An oversized photo showing"
	]

	for pattern in metadata_patterns:
		txt = re.sub(pattern, '   ', txt, flags=re.IGNORECASE)

	# Also catch any remaining lines that are ALL CAPS + colon + value (common in archives)
	txt = re.sub(r'(?m)^[A-Z\s&]{5,}:.*$', '', txt)

	txt = re.sub(r'\\\s*[nrt]', ' ', txt, flags=re.IGNORECASE) # \n, \r, \t
	txt = re.sub(r'\\+[nrt]', ' ', txt, flags=re.IGNORECASE)  # \n, \r, \t
	txt = re.sub(r'\\+', ' ', txt) # remove any stray back‑slashes (e.g. "\ -")

	# # === REMOVE DOCUMENT SERIAL NUMBERS / ARCHIVE IDs ===
	# # Common trailing IDs in parentheses
	# # txt = re.sub(r'\s*\([^()]*\b(?:number|no\.?|photo|negative|item|record|file|usaf|usaaf|nara|gp-|aal-)[^()]*\)\s*$', '', txt, flags=re.IGNORECASE) # (color photo)
	# # txt = re.sub(r'\s*\([^()]*[A-Za-z]{0,4}\d{5,}[A-Za-z]?\)\s*$', '', txt)   # B25604AC, 123456, etc.
	# # Only delete parentheses that consist of *just* an ID (optional 0‑4 letters + 5+ digits)
	# txt = re.sub(r'\s*$$\s*[A-Za-z]{0,4}\d{5,}[A-Za-z]?\s*$$\s*', ' ', txt)

	# txt = re.sub(r'\s*\([^()]*\d{5,}[A-Za-z]?\)\s*$', '', txt)              # pure long numbers
	
	# # Also catch them anywhere if they contain trigger words
	# txt = re.sub(r'\s*\([^()]*\b(?:number|no\.?|photo|negative|item|record|file)[^()]*\)', ' ', txt, flags=re.IGNORECASE)

	# Step 3: Handle newlines/tabs → space
	txt = txt.replace('\r', ' ').replace('\n', ' ').replace('\t', ' ')

	# Step 4: Remove quotation marks (single and double)
	# First: remove 'quoted text' style (with possible spaces)
	txt = re.sub(r'''\s*'\s*''', ' ', txt)
	txt = re.sub(r"^'\s*|\s*'$", ' ', txt)
	# Then double quotes
	txt = txt.replace('""', '"').replace('"', '')
	txt = txt.replace("„", " ") # low double quotation mark (unicode: \u201e)	
	# txt = re.sub(r'["“”„]', ' ', txt) # all double quotes
	txt = txt.replace("‘", " ") # left single quotation mark (unicode: \u2018)	
	
	# txt = txt.replace(r'#', ' ') # not always safe!
	# txt = txt.replace(',', ' ')

	# remove everything inside parantheses (Aggresive)
	# txt = re.sub(r'\([^)]*\)', ' ', txt)
	# === REMOVE ONLY PARENTHETICAL IDs / ARCHIVE REFERENCES (preserve useful ones like (India)) ===

	# 1. Remove parentheses that contain typical ID / catalog trigger words
	txt = re.sub(
		r'\s*\([^()]*\b(?:'
		r'number|no\.?|photo|negative|neg\.?|item|record|file|ref\.?|reference|'
		r'usaf|usaaf|nara|gp-|aal-|serial|catalog|accession|print|slide|frame|'
		r'envelope|note|caption'
		r')[^()]*\)',
		' ',
		txt,
		flags=re.IGNORECASE
	)

	# 2. Remove pure alphanumeric / numeric codes in parentheses
	#    Matches: (B25604AC), (74399AC), (12345), (GP-1234), (A12345B), etc.
	txt = re.sub(r'\s*\([^()]*[A-Za-z]{0,5}\d{4,}[A-Za-z0-9-]*\)', ' ', txt)
	txt = re.sub(r'\s*\([^()]*\d{5,}[A-Za-z]?\)', ' ', txt)

	# 3. Remove very short pure-code parentheses (e.g. (A1), (B24), (X-12))
	txt = re.sub(r'\s*\([A-Za-z]{1,3}[- ]?\d{1,4}[A-Za-z]?\)', ' ', txt)

	# 4. Clean up any leftover empty parentheses
	txt = re.sub(r'\s*\(\s*\)', ' ', txt)

	# # remove everything inside brackets (Aggressive)
	# txt = re.sub(r'\[[^\]]*\]', ' ', txt)

	txt = re.sub(r'-{2,}', ' ', txt)   # multiple dashes
	txt = re.sub(r'\.{2,}', '.', txt)  # ellipses ...
	txt = re.sub(r'[\[\]]', ' ', txt)  # square brackets
	txt = re.sub(r'[\{\}]', ' ', txt)  # curly braces
	txt = re.sub(r'[\(\)]', ' ', txt)  # parentheses

	txt = re.sub(r'\[\?\]', ' ', txt) # remove [?]
	txt = re.sub(r'\s+', ' ', txt) # Collapse all whitespace
	txt = txt.replace("'", "") # stray leftover single quotes (should be none, but safe)
	txt = txt.replace("__APOSTROPHE__", "'") # RESTORE real apostrophes
	txt = txt.strip() # Remove leading/trailing whitespace

	return txt

def get_enriched_description(
	df: pd.DataFrame,
	eng_confidence_th: Optional[float]=None,
	min_length: int=3,
	verbose: bool=False
)-> pd.DataFrame:
	if verbose:
		print(f"\nEnriching document description")
		print(f"  ├─ {type(df)} {df.shape}")
		print(f"  ├─ {list(df.columns)}")
		print(f"  ├─ eng_confidence_th: {eng_confidence_th}")
		print(f"  ├─ min_length: {min_length}")

	# check if title and description are in df.columns:
	if "title" not in df.columns:
		raise ValueError("title column not found in df")
	if "description" not in df.columns:
		raise ValueError("description column not found in df")

	# check if how many empty(Nones) exist in title and description:
	if verbose:
		print(f"  └─ [EMPTY] title: {df['title'].isna().sum()}/{df.shape[0]} "
			f"({df['title'].isna().sum()/df.shape[0]*100:.2f}%) "
			f"description: {df['description'].isna().sum()}/{df.shape[0]} "
			f"({df['description'].isna().sum()/df.shape[0]*100:.2f}%)"
		)

	# safety check if enriched_document_description already exists in df.columns:
	if "enriched_document_description" in df.columns:
		df = df.drop(columns=['enriched_document_description'])
		if verbose:
			print("enriched_document_description column already exists. Dropped it...")
			print(f"df: {df.shape} {type(df)} {list(df.columns)}")

	df_enriched = df.copy(deep=True)
	
	if verbose:
		print(f"df_enriched: {df_enriched.shape} {type(df_enriched)} {list(df_enriched.columns)}")

	def combine_enriched_description(row):
		# Easily add 'keywords' or other columns to this list later
		columns_to_check = ['title', 'description'] 
		parts = []
		
		for col in columns_to_check:
			# Safely check for NaNs and empty strings
			if col in row and pd.notna(row[col]) and str(row[col]).strip():
				cleaned = basic_clean(str(row[col]))
				
				# Only append if it's valid AND not already in our list (prevents duplicates)
				if cleaned and cleaned not in parts:
					parts.append(cleaned)
								
		return ". ".join(parts)

	df_enriched['enriched_document_description'] = df_enriched.apply(
		combine_enriched_description, 
		axis=1
	)

	# Filter out samples with text < min_length
	df_enriched['enriched_document_description'] = df_enriched['enriched_document_description'].apply(
		lambda x: x if isinstance(x, str) and x.strip() and len(x.strip()) >= min_length else None
	)

	# Ensure proper ending
	df_enriched['enriched_document_description'] = df_enriched['enriched_document_description'].apply(
		lambda x: x.rstrip('.') + '.' if x and isinstance(x, str) and not x.endswith('.') else x
	)

	# length = 0 => None
	df_enriched['enriched_document_description'] = df_enriched['enriched_document_description'].apply(
		lambda x: x if x and isinstance(x, str) and x.strip() and x.strip() != '.' else None
	)

	# exclude texts that are not English:
	if eng_confidence_th:
		df_enriched['enriched_document_description'] = df_enriched['enriched_document_description'].apply(
			lambda x: x 
			if isinstance(x, str) and is_english(text=x, confidence_threshold=eng_confidence_th, use_shortlist=True, verbose=verbose)
			else None
		)

	# Filter out samples with text < min_length (final check)
	df_enriched['enriched_document_description'] = df_enriched['enriched_document_description'].apply(
		lambda x: x if isinstance(x, str) and x.strip() and len(x.strip()) >= min_length else None
	)
		
	if verbose:
		print("-"*60)
		print(type(df_enriched), df_enriched.shape)
		print(
			f"\n[EMPTY] enriched_document_description: "
			f"{df_enriched['enriched_document_description'].isna().sum()} "
			f"out of {df_enriched.shape[0]} total samples "
			f"({df_enriched['enriched_document_description'].isna().sum()/df_enriched.shape[0]*100:.2f}%) "
		)
		print(f"[TOO-SHORT] enriched_document_description: {df_enriched['enriched_document_description'].isna().sum()}")
		print(f"")
		print(df_enriched.info(verbose=verbose, memory_usage="deep"))
		print("-"*60)

	return df_enriched

def validate_cleaning_quality(df: pd.DataFrame, text_column: str = 'enriched_document_description', top_n: int = 100):
		"""
		Improved validation that distinguishes between:
		- Metadata artifacts (BAD)
		- Natural language patterns (GOOD)
		"""
		from nltk import ngrams
		from nltk.tokenize import word_tokenize
		
		print(f"Analyzing {len(df)} samples for cleaning quality...")
		
		all_text = ' '.join(df[text_column].dropna().astype(str).tolist())
		tokens = word_tokenize(all_text.lower())
		
		results = {
				'total_samples': len(df),
				'warnings': [],
				'informational': [],  # NEW: Non-problematic patterns
				'recommendations': [],
				'suspicious_patterns': {}
		}
		
		# === 1. Check for metadata field names (ACTUAL PROBLEMS) ===
		metadata_indicators = [
				'category:', 'subcategory:', 'subjects:', 'war theater:', 'photo series:',
				'property number:', 'reference number:', 'photographer:', 'history:',
				'original caption:', 'description:', 'project:', 'credit:',
		]
		
		found_metadata = []
		for indicator in metadata_indicators:
				count = all_text.lower().count(indicator)
				if count > len(df) * 0.01:  # Appears in >1% of samples
						found_metadata.append((indicator, count))
						results['warnings'].append(f"⚠️ Found '{indicator}' {count} times ({count/len(df)*100:.1f}% of samples)")
		
		if found_metadata:
				results['suspicious_patterns']['metadata_fields'] = found_metadata
		
		# === 2. Bigram analysis - FILTER OUT NATURAL LANGUAGE ===
		bigrams = list(ngrams(tokens, 2))
		bigram_freq = Counter(bigrams)
		top_bigrams = bigram_freq.most_common(top_n)
		
		# Define natural English stopword bigrams (NOT problems)
		natural_bigrams = {
				'of the', 'in the', 'at the', 'on the', 'to the', 'for the',
				'from the', 'by the', 'with the', 'as the', 'is the', 'was the',
				'and the', 'or the', 'that the', 'this the', 'which the',
		}
		
		suspicious_bigrams = []
		informational_bigrams = []
		
		for bigram, count in top_bigrams[:50]:
				phrase = ' '.join(bigram)
				frequency_pct = (count / len(df)) * 100
				
				# Skip natural language patterns
				if phrase in natural_bigrams:
						if frequency_pct > 5:
								informational_bigrams.append((phrase, count, frequency_pct, "Natural English"))
						continue
				
				# Flag entity names separately (informational, not problems)
				if any(word[0].isupper() for word in bigram):  # Contains capitalized words
						if frequency_pct > 5:
								informational_bigrams.append((phrase, count, frequency_pct, "Entity/Place name"))
						continue
				
				# Now flag actual suspicious patterns
				if frequency_pct > 8:  # Raised threshold for non-natural patterns
						suspicious_bigrams.append((phrase, count, frequency_pct))
		
		if suspicious_bigrams:
				results['suspicious_patterns']['frequent_bigrams'] = suspicious_bigrams
				print("\n⚠️ Suspiciously frequent bigrams (non-natural, appear in >8% of samples):")
				for phrase, count, pct in suspicious_bigrams:
						print(f"   '{phrase}': {count} times ({pct:.1f}%)")
		
		if informational_bigrams:
				print("\n✅ Informational patterns (expected in historical dataset):")
				for phrase, count, pct, reason in informational_bigrams[:10]:
						print(f"   '{phrase}': {count} times ({pct:.1f}%) - {reason}")
		
		# === 3. Generate smart recommendations ===
		if not results['warnings']:
				results['recommendations'].append("✅ Text appears well-cleaned!")
				results['recommendations'].append("📊 Frequent patterns are natural language or entity names")
		else:
				results['recommendations'].append(f"❌ Found {len(results['warnings'])} potential issues")
				results['recommendations'].append("🔧 Consider adding these patterns to basic_clean():")
				
				for indicator, count in found_metadata:
						results['recommendations'].append(f"   r'\\b{re.escape(indicator)}\\b'")
		
		return results

def detect_outlier_samples(df: pd.DataFrame, text_column: str = 'enriched_document_description'):
		"""
		Find samples that are statistical outliers (likely have cleaning issues).
		"""		
		df_analysis = df.copy()
		
		# Calculate text statistics
		df_analysis['text_length'] = df_analysis[text_column].str.len()
		df_analysis['word_count'] = df_analysis[text_column].str.split().str.len()
		df_analysis['uppercase_ratio'] = df_analysis[text_column].apply(
				lambda x: sum(1 for c in str(x) if c.isupper()) / max(len(str(x)), 1)
		)
		df_analysis['digit_ratio'] = df_analysis[text_column].apply(
				lambda x: sum(1 for c in str(x) if c.isdigit()) / max(len(str(x)), 1)
		)
		df_analysis['special_char_ratio'] = df_analysis[text_column].apply(
				lambda x: sum(1 for c in str(x) if not c.isalnum() and not c.isspace()) / max(len(str(x)), 1)
		)
		
		# Detect outliers using IQR method
		outliers = {}
		
		for col in ['text_length', 'uppercase_ratio', 'digit_ratio', 'special_char_ratio']:
				Q1 = df_analysis[col].quantile(0.25)
				Q3 = df_analysis[col].quantile(0.75)
				IQR = Q3 - Q1
				
				lower_bound = Q1 - 3 * IQR
				upper_bound = Q3 + 3 * IQR
				
				outlier_mask = (df_analysis[col] < lower_bound) | (df_analysis[col] > upper_bound)
				outlier_indices = df_analysis[outlier_mask].index.tolist()
				
				if outlier_indices:
						outliers[col] = outlier_indices
						print(f"\n⚠️ Found {len(outlier_indices)} outliers in {col}")
						print(f"   Normal range: {lower_bound:.3f} - {upper_bound:.3f}")
						print(f"   Sample outliers:")
						for idx in outlier_indices[:3]:
								if idx in df_analysis.index:
										col_value = df_analysis.loc[idx, col]
										text_value = df_analysis.loc[idx, text_column]
										if col_value is not None and text_value is not None and isinstance(text_value, str):
												print(f"      [{idx}] {col}={col_value:.3f}")
												print(f"          Text preview: {text_value[:150]}...")
										else:
												print(f"      [{idx}] {col}={col_value if col_value is not None else 'N/A'} - [No valid text]")
								else:
										print(f"      [{idx}] [Index not found]")
		
		return outliers, df_analysis

def find_repeated_substrings(df: pd.DataFrame, text_column: str = 'enriched_document_description', min_length: int = 10, min_frequency: int = 100):
		"""
		Find substrings that appear verbatim across many samples.
		These are likely metadata artifacts or boilerplate text.
		"""
		from collections import defaultdict
		
		print(f"Searching for repeated substrings (min_length={min_length}, min_frequency={min_frequency})...")
		
		# Extract all substrings of sufficient length
		substring_counts = defaultdict(int)
		
		for text in df[text_column].dropna():
				text_str = str(text)
				# Generate all substrings of min_length
				for i in range(len(text_str) - min_length + 1):
						substring = text_str[i:i+min_length]
						# Only count if it's not just whitespace or punctuation
						if len(substring.strip()) >= min_length - 2:
								substring_counts[substring] += 1
		
		# Filter by frequency
		frequent_substrings = {
				substring: count 
				for substring, count in substring_counts.items() 
				if count >= min_frequency
		}
		
		# Sort by frequency
		sorted_substrings = sorted(frequent_substrings.items(), key=lambda x: x[1], reverse=True)
		
		print(f"\nFound {len(sorted_substrings)} repeated substrings:")
		for substring, count in sorted_substrings[:20]:
				frequency_pct = (count / len(df)) * 100
				print(f"   '{substring}': {count} times ({frequency_pct:.1f}%)")
		
		return sorted_substrings

def sample_based_quality_check(df: pd.DataFrame, text_column: str = 'enriched_document_description', sample_size: int = 100):
		"""
		Random sample inspection with automated checks.
		"""
		import random
		
		sample_df = df.sample(n=min(sample_size, len(df)), random_state=42)
		
		issues_found = {
				'has_metadata_fields': [],
				'has_long_numbers': [],
				'has_bracketed_content': [],
				'too_short': [],
				'too_many_special_chars': [],
				'mostly_uppercase': []
		}
		
		for idx, row in sample_df.iterrows():
				text = str(row[text_column])
				
				# Check 1: Metadata field names
				if re.search(r'\b(category|subcategory|subjects|war theater|photo series|property number):', text, re.IGNORECASE):
						issues_found['has_metadata_fields'].append(idx)
				
				# Check 2: Long numbers (likely IDs)
				if re.search(r'\b\d{6,}\b', text):
						issues_found['has_long_numbers'].append(idx)
				
				# Check 3: Bracketed content
				if re.search(r'\[[^\]]{3,}\]', text):
						issues_found['has_bracketed_content'].append(idx)
				
				# Check 4: Too short (< 20 chars)
				if len(text.strip()) < 20:
						issues_found['too_short'].append(idx)
				
				# Check 5: Too many special characters
				special_char_ratio = sum(1 for c in text if not c.isalnum() and not c.isspace()) / max(len(text), 1)
				if special_char_ratio > 0.15:
						issues_found['too_many_special_chars'].append(idx)
				
				# Check 6: Mostly uppercase (likely metadata)
				if len(text) > 20:
						uppercase_ratio = sum(1 for c in text if c.isupper()) / len(text)
						if uppercase_ratio > 0.3:
								issues_found['mostly_uppercase'].append(idx)
		
		# Print results
		print(f"\nQuality check on {sample_size} random samples:")
		print("="*80)
		
		total_issues = sum(len(issues) for issues in issues_found.values())
		
		if total_issues == 0:
				print("✅ No issues found! Text appears well-cleaned.")
		else:
				print(f"⚠️ Found issues in {total_issues} samples:\n")
				
				for issue_type, indices in issues_found.items():
						if indices:
								percentage = (len(indices) / sample_size) * 100
								print(f"   {issue_type}: {len(indices)} samples ({percentage:.1f}%)")
								
								# Show example
								if indices:
										example_idx = indices[0]
										# Check if index exists in dataframe
										if example_idx in df.index:
												example_text = df.loc[example_idx, text_column]
												if example_text is not None and isinstance(example_text, str):
														print(f"      Example [{example_idx}]: {example_text[:200]}...")
												else:
														print(f"      Example [{example_idx}]: [No valid text content]")
										else:
												print(f"      Example [{example_idx}]: [Index not found in DataFrame]")
										print()
		
		return issues_found

def compare_cleaning_versions(df: pd.DataFrame, before_col: str = 'description', after_col: str = 'enriched_document_description', n_samples: int = 10):
		"""
		Display side-by-side comparison of text before and after cleaning.
		"""
		import textwrap
		
		print("BEFORE/AFTER CLEANING COMPARISON")
		print("="*120)
		
		sample_df = df.sample(n=n_samples, random_state=42)
		
		for idx, row in sample_df.iterrows():
				before_val = row.get(before_col)
				after_val = row.get(after_col)
				
				before = str(before_val)[:300] if before_val is not None else "[No content]"
				after = str(after_val)[:300] if after_val is not None else "[No content]"
				
				print(f"\nSample #{idx}:")
				print("-"*120)
				print("BEFORE:")
				print(textwrap.fill(before, width=110))
				print("\nAFTER:")
				print(textwrap.fill(after, width=110))
				print("-"*120)

def validate_text_cleaning_pipeline(df: pd.DataFrame, text_column: str):
	print("\nTEXT CLEANING QUALITY VALIDATION PIPELINE")
	# Step 1: N-gram analysis
	print("\n[1/5] Running N-gram frequency analysis...")
	validation_results = validate_cleaning_quality(df, text_column)
	
	# Step 2: Outlier detection
	print("\n[2/5] Detecting statistical outliers...")
	outliers, stats_df = detect_outlier_samples(df, text_column)
	
	# Step 3: Repeated substring search
	print("\n[3/5] Searching for repeated substrings...")
	repeated_patterns = find_repeated_substrings(df, text_column, min_length=15, min_frequency=50)
	
	# Step 4: Sample-based quality check
	print("\n[4/5] Running sample-based quality checks...")
	quality_issues = sample_based_quality_check(df, text_column, sample_size=200)
	
	# Step 5: Generate cleaning recommendations
	print("\n[5/5] Generating recommendations...")
	
	recommendations = []
	
	# Based on n-gram analysis
	if 'frequent_bigrams' in validation_results.get('suspicious_patterns', {}):
		recommendations.append("\n📝 Recommended additions to basic_clean() based on bigrams:")
		for phrase, count, pct in validation_results['suspicious_patterns']['frequent_bigrams'][:10]:
			recommendations.append(f"   r'\\b{phrase}\\b',  # Appears in {pct:.1f}% of samples")
	
	# Based on repeated substrings
	if repeated_patterns:
		recommendations.append("\n📝 Recommended additions based on repeated substrings:")
		for substring, count in repeated_patterns[:5]:
			frequency_pct = (count / len(df)) * 100
			# Clean the substring for use in regex
			cleaned = re.escape(substring.strip())
			recommendations.append(f"   r'{cleaned}',  # Appears {count} times ({frequency_pct:.1f}%)")
	
	print("\nVALIDATION SUMMARY\n")
	
	if not validation_results['warnings'] and not quality_issues:
		print("✅ Text cleaning quality is GOOD - safe to proceed with LLM extraction")
	else:
		print("⚠️ Text cleaning quality needs improvement")
		print(f"\nFound {len(validation_results['warnings'])} warnings")
		print("\nRecommended actions:")
		for rec in recommendations:
			print(rec)
	
	results = {
		'validation_results': validation_results,
		'outliers': outliers,
		'repeated_patterns': repeated_patterns,
		'quality_issues': quality_issues,
		'recommendations': recommendations
	}

	print(json.dumps(results, indent=2, ensure_ascii=False))

	return results
