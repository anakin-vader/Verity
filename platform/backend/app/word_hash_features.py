import copy
import hashlib
from .preprocessing import tokenize, PREPROCESSING_VERSION

class HashVocabulary:
    def __init__(self, value: dict):
        if (value.get("feature_contract") != "verity-isolated-word-hash-v1"
            or value.get("preprocessing_version") != PREPROCESSING_VERSION
            or type(value.get("max_length")) is not int or value["max_length"] != 64
            or type(value.get("hash_buckets")) is not int or value["hash_buckets"] != 4096):
            raise ValueError("Unsupported word/hash feature contract")
        mapping = value.get("token_to_id")
        if (not isinstance(mapping, dict) or len(mapping) != 40000
            or mapping.get("<pad>") != 0 or mapping.get("<unk>") != 1
            or any(not isinstance(k, str) or type(v) is not int for k, v in mapping.items())
            or set(mapping.values()) != set(range(40000))):
            raise ValueError("Invalid candidate vocabulary identity/range")
        self.token_to_id = copy.deepcopy(mapping)
        self.max_length = 64

    def encode(self, text: str):
        tokens = tokenize(text)
        used = tokens[:self.max_length]
        if not any(any(c.isalnum() for c in token) for token in used):
            raise ValueError("Text has no usable tokens")
        ids = [self.token_to_id[t] if t in self.token_to_id else
               40000 + int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "little") % 4096
               for t in used]
        return ids + [0] * (64-len(ids)), {
            "token_count": len(tokens),
            "unknown_token_ratio": sum(t not in self.token_to_id for t in used)/len(used),
            "truncated": len(tokens) > 64,
        }

