"""Mood detection without an API key."""
import pytest

from core.mood_analyzer import MoodAnalyzer
from core.recommendation import RecommendationEngine


@pytest.fixture(name="analyzer", scope="module")
def fixture_analyzer():
    analyzer = MoodAnalyzer()
    analyzer.openai_client = None
    return analyzer


# These hold with VADER and with the simpler analyzer used when it can't be downloaded.
@pytest.mark.parametrize("text, mood", [
    # Keywords must not match inside other words: mad/made, lock/clock
    ("I made pancakes and feel wonderful", 'happy'),
    ("Watching the clock at home", 'calm'),
    # "I" is a substring of "positive", so this used to be happy
    ("I want to hear jazz", 'calm'),
    # Negated words don't count
    ("I'm not sad at all, I feel great", 'happy'),
    # Common endings still match
    ("Relaxing on the couch", 'calm'),
    ("Studying for exams", 'focused'),
    ("I need high-energy music for an intense workout session", 'energetic'),
    ("I'm hosting a party and need upbeat danceable music", 'party'),
    ("I'm angry and need some intense music", 'angry'),
])
def test_detected_mood(analyzer, text, mood):
    assert analyzer.analyze_mood(text)['primary_mood'] == mood


def test_funeral_is_not_a_party(analyzer):
    assert analyzer.analyze_mood("Heading to a funeral today")['primary_mood'] in {'calm', 'melancholic'}


@pytest.mark.parametrize("text", ["I hate everything right now", "What an awful, horrible day"])
def test_negative_text_is_a_low_mood(analyzer, text):
    assert analyzer.analyze_mood(text)['primary_mood'] in {'sad', 'melancholic'}


def test_text_without_mood_words_scores_nothing(analyzer):
    assert set(analyzer.detect_mood_keywords("I am at the office").values()) == {0}
    assert set(analyzer.detect_mood_keywords("").values()) == {0}


def test_every_mood_builds_a_chatgpt_prompt(analyzer):
    # The mood's description used to be unpacked as a range, so ChatGPT was never asked.
    engine = RecommendationEngine()
    for mood, preferences in analyzer.mood_mappings.items():
        prompt = engine._create_song_analysis_prompt(mood, '', [], 5, preferences)
        assert "- valence:" in prompt
