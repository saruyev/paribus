"""Pipeline components: VAD, audio tagger, language ID and ASR, one subpackage per kind.

Each subpackage holds the kind's protocol and registry in its `__init__`, the built-in
runtimes next to it, and `scoring` for its benchmark. Feature packs (`engine/features`) and
the agent use components only through those protocols, so a user's own model registered
from a plugin is used exactly like a built-in one (architecture section 5.2).
"""
