import pytest

from sanitizer import (
    ABBREVIATIONS,
    apply_default_emotion,
    clean_discord_markup,
    extract_edge_cue,
    has_tag,
    is_silent,
    normalize_for_cache,
    normalize_tag,
    sanitize,
    truncate,
)


def text_of(content: str, **kw) -> str | None:
    result = sanitize(content, **kw)
    return result.text if result else None


# ------------------------------------------------------------ emoji -> audio tags


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("lol 😂", "[laughs] lol"),
        ("😂 lol", "[laughs] lol"),
        ("that's hilarious 🤣🤣🤣", "[laughs] that's hilarious"),
        ("nooo 😭", "[crying] nooo"),
        ("ich vermisse dich 😢", "[crying] ich vermisse dich"),
        ("😡 why would you do that", "[mad] why would you do that"),
        ("are you kidding me 🤬", "[mad] are you kidding me"),
        ("ich bin so müde 😴", "[tired] ich bin so müde"),
        ("😳 oh no", "[nervously] oh no"),
        ("ugh 😮‍💨", "[sighs] ugh"),  # ZWJ sequence beats plain 😮
        ("wow 😮", "[surprised] wow"),
    ],
)
def test_edge_emoji_maps_to_tag(content, expected):
    assert text_of(content) == expected


@pytest.mark.parametrize("content", ["😂", "😭😭", "XDDD", "[sighs]", "[laughs] 😂"])
def test_emoji_or_tag_only_message_skipped_by_default(content):
    assert sanitize(content) is None


def test_emoji_only_message_allowed_when_opted_in():
    result = sanitize("😂", allow_tag_only=True)
    assert result is not None
    assert result.text == "[laughs]"
    assert result.tag_source == "emoji"
    assert text_of("[sighs]", allow_tag_only=True) == "[sighs]"


@pytest.mark.parametrize("content", ["// don't read this", "  //shh", "//"])
def test_silent_prefix_skipped(content):
    assert is_silent(content)
    assert sanitize(content) is None


def test_double_slash_not_at_start_is_spoken():
    assert text_of("see a/b // c") == "see a/b // c"


def test_apply_default_emotion():
    assert apply_default_emotion("hi", "[cheerful]") == "[cheerful] hi"
    assert apply_default_emotion("[sad] hi", "[cheerful]") == "[sad] hi"
    assert apply_default_emotion("hi", None) == "hi"


def test_leading_cue_beats_trailing_cue():
    assert text_of("😭 that's so funny 😂") == "[crying] that's so funny"


def test_first_mapped_emoji_in_run_wins_and_unmapped_ignored():
    assert text_of("bruh 👍😂😭") == "[laughs] bruh"


def test_mid_text_emoji_is_stripped_but_not_mapped():
    result = sanitize("this 😂 is funny")
    assert result is not None
    assert result.text == "this is funny"
    assert result.tag_source == "none"


def test_explicit_tag_takes_precedence_over_emoji():
    result = sanitize("[whispers] don't tell them 😂")
    assert result is not None
    assert result.text == "[whispers] don't tell them"
    assert result.tag_source == "explicit"


def test_explicit_tag_anywhere_blocks_emoji_mapping():
    assert text_of("ok so [sighs] whatever 😡") == "ok so [sighs] whatever"


def test_unmapped_emoji_and_skin_tones_are_stripped():
    assert text_of("nice 👍🏽 ❤️ ✨") == "nice"


def test_unmapped_emoji_only_message_is_skipped():
    assert sanitize("👍") is None
    assert sanitize("❤️🔥") is None


def test_german_umlauts_preserved():
    assert text_of("Schöne Grüße, bis später 😊") == "Schöne Grüße, bis später"


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("haha xD", "[laughs] haha"),
        ("XDDD lol", "[laughs] lol"),
        ("that sucks :(", "[sad] that sucks"),
        ("ok :)", "ok"),  # mapped to no tag, but stripped
        (":'( why", "[crying] why"),
        ("hi :) xD", "[laughs] hi"),  # multiple edge emoticons peeled
    ],
)
def test_ascii_emoticons(content, expected):
    assert text_of(content) == expected


def test_extract_edge_cue_returns_none_when_no_cue():
    assert extract_edge_cue("hello there") == (None, "hello there")


# --------------------------------------------------------------- default emotion


def test_default_emotion_applied_when_no_tag():
    result = sanitize("hello", default_emotion="[cheerful]")
    assert result is not None
    assert result.text == "[cheerful] hello"
    assert result.tag_source == "default"


def test_default_emotion_not_applied_over_emoji_or_explicit():
    assert text_of("hi 😂", default_emotion="[cheerful]") == "[laughs] hi"
    assert text_of("[sad] hi", default_emotion="[cheerful]") == "[sad] hi"


# -------------------------------------------------------------- Discord markup


def test_user_mentions_resolved_to_names():
    names = {"123456": "Max"}
    assert text_of("<@123456> komm mal", names=names) == "Max komm mal"
    assert text_of("hey <@!123456>", names=names) == "hey Max"


def test_unknown_mention_becomes_someone():
    assert text_of("<@999> hi") == "someone hi"


def test_role_channel_and_everyone():
    assert clean_discord_markup("<@&1> in <#2> @everyone").split() == [
        "a", "role", "in", "a", "channel", "everyone",
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("name", "pepe laugh that's funny"), ("remove", "that's funny")],
)
def test_custom_emoji(mode, expected):
    assert text_of("<:pepe_laugh:123456> that's funny", custom_emoji_mode=mode) == expected


def test_animated_custom_emoji():
    assert text_of("yo <a:party:42>") == "yo party"


def test_timestamp_and_slash_command():
    assert text_of("meet at <t:1700000000:R>") == "meet at a timestamp"
    assert text_of("use </tts join:123>") == "use tts join"


def test_markdown_stripped():
    assert text_of("**really** __important__ ~~not~~ ||secret||") == ("really important not secret")
    assert text_of("> quoted line") == "quoted line"
    assert text_of("this is *so* good") == "this is so good"


def test_code_block_replaced():
    assert text_of("look:\n```py\nprint(1)\n```") == "look: a code block"
    assert text_of("run `uv sync`") == "run uv sync"


# ------------------------------------------------------------------------ links


def test_url_replaced_with_a_link():
    assert text_of("check https://example.com/a?b=1 now") == "check a link now"
    assert text_of("www.example.com ist cool") == "a link ist cool"


def test_multiple_links_collapse():
    assert text_of("https://a.com https://b.com wow") == "some links wow"


def test_masked_link_reads_label_and_is_not_a_tag():
    result = sanitize("read [the docs](https://example.com)")
    assert result is not None
    assert result.text == "read the docs"
    assert result.tag_source == "none"


@pytest.mark.parametrize(
    "content",
    [
        "https://tenor.com/view/funny-gif-123",
        "<https://example.com>",
        "https://a.com https://b.com",
        "https://a.com 👍",
        "",
        "   ",
    ],
)
def test_link_only_or_empty_messages_skipped(content):
    assert sanitize(content) is None


# ------------------------------------------------------------------- truncation


def test_short_text_not_truncated():
    assert truncate("hello", 10) == ("hello", False)


def test_truncate_at_word_boundary_with_ellipsis():
    text, cut = truncate("one two three four five six seven", 20)
    assert cut
    assert len(text) <= 20
    assert text.endswith("…")
    assert text == "one two three four…"


def test_truncate_prefers_sentence_end():
    text, cut = truncate("This is the first sentence. And here comes another long one", 40)
    assert cut
    assert text == "This is the first sentence."


def test_truncate_never_splits_tag():
    text, _ = truncate("aaaa bbbb cccc dddd [whispers] secret", 26)
    assert "[" not in text


def test_long_message_truncated_to_default_limit():
    result = sanitize("word " * 100)
    assert result is not None
    assert result.truncated
    assert len(result.text) <= 180


def test_long_message_skipped_when_configured():
    assert sanitize("word " * 100, skip_overlong=True) is None


# ----------------------------------------------------------------- tag helpers


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("cheerful", "[cheerful]"),
        ("[Whispers]", "[whispers]"),
        ("  happy   and excited ", "[happy and excited]"),
        ("none", None),
        ("", None),
        (None, None),
        ("[off]", None),
    ],
)
def test_normalize_tag(value, expected):
    assert normalize_tag(value) == expected


@pytest.mark.parametrize("bad", ["123", "[<script>]", "a" * 50, "tag]evil[x"])
def test_normalize_tag_rejects_invalid(bad):
    with pytest.raises(ValueError):
        normalize_tag(bad)


def test_has_tag():
    assert has_tag("[laughs] ok")
    assert not has_tag("see [1] and [ ]")


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("OK", "ok", True),
        ("ok!!!", "ok!", True),
        ("ok.", "ok", True),
        ("  ja   ", "ja", True),
        ("ok?", "ok", False),
        ("ok...", "ok", False),
        # stretched reactions share one cache entry
        ("noooooo", "nooo", True),
        ("NOOOO", "nooo", True),
        ("jaaaaa", "jaaa", True),
        ("hahahaha", "haha", True),
        ("hahaha", "haha", True),
        ("lolololol", "lolol", True),
        ("nooo", "no", False),  # 3 letters are kept as-is
    ],
)
def test_normalize_for_cache(a, b, same):
    assert (normalize_for_cache(a) == normalize_for_cache(b)) is same


@pytest.mark.parametrize("word", ["banana", "Mississippi", "Kaffee", "aaa"])
def test_normalize_for_cache_leaves_normal_words(word):
    assert normalize_for_cache(word) == word.casefold()


# ---------------------------------------------------------------- abbreviations


@pytest.mark.parametrize(("short", "spoken"), sorted(ABBREVIATIONS.items()))
def test_every_builtin_abbreviation_expands(short, spoken):
    assert text_of(f"x {short} y") == f"x {spoken} y"


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("ngl that was wp", "not gonna lie that was well played"),
        ("kp, vllt später", "keinen Plan, vielleicht später"),
        ("NGL Idk TBH", "not gonna lie I don't know to be honest"),
        ("brb!", "be right back!"),
        ("(afk)", "(away from keyboard)"),
        ("g2g 😂", "[laughs] got to go"),
    ],
)
def test_abbreviations_in_sentences(content, expected):
    assert text_of(content) == expected


@pytest.mark.parametrize(
    "content",
    [
        "im Haus am See, die mom",
        "i u r k",
        "party fry kappa Ägypten",  # contain "ty", "fr", "ka", "gy"
        "übg ngl_x 5mb",  # umlauts, underscores and digits are part of a word
    ],
)
def test_abbreviations_leave_other_words_alone(content):
    assert text_of(content) == content


def test_audio_tags_are_not_expanded():
    assert text_of("[fr] fr [ty so much] ok") == "[fr] for real [ty so much] ok"
    assert text_of("hi", default_emotion="[jk]") == "[jk] hi"


def test_links_and_mentioned_names_are_not_expanded():
    assert text_of("see https://x.com/idk?ty=1 pls") == "see a link please"
    assert text_of("<@1> ty", names={"1": "Ty"}) == "Ty thanks"


def test_custom_abbreviations_override_add_and_disable():
    custom = {"GG": "great game", "mb": "", "mfg": "mit freundlichen Grüßen", "nt": None}
    assert text_of("gg mb mfg nt", custom_abbreviations=custom) == (
        "great game mb mit freundlichen Grüßen nt"
    )


def test_expansion_can_be_turned_off():
    assert text_of("idk gg", expand_abbreviations=False) == "idk gg"


def test_expanded_text_respects_max_chars():
    result = sanitize("idk " * 20, max_chars=40)
    assert result is not None
    assert result.truncated
    assert len(result.text) <= 40
    assert result.text.startswith("I don't know")
    assert sanitize("idk idk", max_chars=10, skip_overlong=True) is None
