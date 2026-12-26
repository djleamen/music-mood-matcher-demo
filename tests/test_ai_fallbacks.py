"""OpenAI failures must fall back to the local algorithms, once."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import openai
import pandas as pd
import pytest

from core.mood_analyzer import MoodAnalyzer
from core.recommendation import RecommendationEngine

SAD = {
    'primary_mood': 'sad',
    'reasoning': '',
    'audio_preferences': {'valence': (0.0, 0.4), 'energy': (0.0, 0.5)},
}


def api_down():
    # Base class of every SDK error (connection, auth, rate limit, 5xx).
    return openai.OpenAIError("Connection error.")


def replying(text):
    client = MagicMock()
    message = SimpleNamespace(content=text)
    client.chat.completions.create.return_value = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    return client


@pytest.fixture(name="tracks")
def fixture_tracks():
    return pd.DataFrame([
        {'name': f'Song {i}', 'artist': f'Artist {i}', 'danceability': 0.3, 'energy': 0.2,
         'valence': 0.2, 'tempo': 80, 'acousticness': 0.6, 'speechiness': 0.05,
         'instrumentalness': 0.0, 'liveness': 0.1, 'popularity': 50}
        for i in range(12)
    ])


def test_mood_analysis_survives_api_error():
    analyzer = MoodAnalyzer()
    analyzer.openai_client = MagicMock()
    analyzer.openai_client.chat.completions.create.side_effect = api_down()

    result = analyzer.analyze_mood("I feel down and want something quiet")

    assert result['primary_mood'] in analyzer.mood_mappings
    assert result.get('method') != 'openai'


def test_playlist_survives_api_error(tracks):
    engine = RecommendationEngine()
    engine.openai_client = MagicMock()
    engine.openai_client.chat.completions.create.side_effect = api_down()

    playlist = engine.generate_mood_playlist(SAD, tracks, playlist_size=4)

    assert len(playlist) == 4
    assert engine.openai_client.chat.completions.create.call_count == 1


def test_unusable_reply_falls_back_without_asking_again(tracks):
    engine = RecommendationEngine()
    engine.openai_client = replying("Sorry, I can't help with that.")

    playlist = engine.generate_mood_playlist(SAD, tracks, playlist_size=4)

    assert len(playlist) == 4
    assert engine.openai_client.chat.completions.create.call_count == 1


def test_song_analysis_and_comparison_survive_api_error():
    engine = RecommendationEngine()
    engine.openai_client = MagicMock()
    engine.openai_client.chat.completions.create.side_effect = api_down()
    song = {'name': 'Song 0', 'artist': 'Artist 0', 'valence': 0.2, 'energy': 0.2}

    assert isinstance(engine.get_ai_song_analysis(song, 'sad'), str)
    assert isinstance(engine.compare_songs_for_mood([song, dict(song, name='Song 1')], 'sad'), dict)


def test_chatgpt_picks_and_explanations_are_used(tracks):
    engine = RecommendationEngine()
    engine.openai_client = replying(
        '{"recommended_song_ids": ["3", "7"], "song_explanations": {"3": "Slow and tender"}}')
    mood = dict(SAD, audio_preferences=MoodAnalyzer().mood_mappings['sad'])

    playlist = engine.generate_mood_playlist(mood, tracks, playlist_size=2)

    assert list(playlist['name']) == ['Song 3', 'Song 7']
    assert playlist.iloc[0]['ai_explanation'] == "Slow and tender"
    assert playlist.iloc[1]['ai_explanation']
    assert playlist['mood_score'].between(0, 1).all()
