"""Per-track feedback and playlist assembly in the standard (non-AI) path."""
import numpy as np
import pandas as pd
import pytest

from core.recommendation import RecommendationEngine

track_key = RecommendationEngine.track_key

SAD = {'primary_mood': 'sad', 'audio_preferences': {'valence': (0.0, 0.4), 'energy': (0.0, 0.5)}}
FEATURES = {'danceability': 0.3, 'energy': 0.2, 'valence': 0.2, 'tempo': 80, 'acousticness': 0.6,
            'speechiness': 0.05, 'instrumentalness': 0.0, 'liveness': 0.1, 'popularity': 50}


def tracks(*pairs):
    return pd.DataFrame([{'name': name, 'artist': artist, **FEATURES} for artist, name in pairs])


@pytest.fixture(name="engine")
def fixture_engine():
    engine = RecommendationEngine()
    engine.openai_client = None
    return engine


def test_thumbs_down_and_up_apply_to_the_rated_track(engine):
    # Same artist, identical features: only track-level feedback can separate them.
    library = tracks(('Johnny Cash', 'Hurt'), ('Johnny Cash', 'Ring of Fire'))
    engine.add_feedback(track_key('Johnny Cash', 'Hurt'), 'Johnny Cash', 'sad', 0.0)
    engine.add_feedback(track_key('Johnny Cash', 'Ring of Fire'), 'Johnny Cash', 'sad', 1.0)

    playlist = engine.generate_mood_playlist(SAD, library, playlist_size=1, use_ai_enhancement=False)

    assert playlist.iloc[0]['name'] == 'Ring of Fire'


def test_same_title_by_different_artists_are_different_tracks():
    assert track_key('Nine Inch Nails', 'Hurt') != track_key('Johnny Cash', 'Hurt')


def test_playlist_never_repeats_a_track(engine):
    # One artist, so the diversity rule admits one track and the rest are random fills.
    library = tracks(*[('Same Artist', f'Song {i}') for i in range(10)])

    for seed in range(25):
        engine.rng = np.random.default_rng(seed)
        playlist = engine.generate_mood_playlist(SAD, library, playlist_size=5,
                                                 diversity_factor=0.0, use_ai_enhancement=False)
        assert len(playlist) == 5
        assert playlist['name'].is_unique, f"seed {seed}: {list(playlist['name'])}"


def test_playlist_is_capped_by_library_size(engine):
    library = tracks(*[('Same Artist', f'Song {i}') for i in range(3)])
    playlist = engine.generate_mood_playlist(SAD, library, playlist_size=5,
                                             diversity_factor=0.0, use_ai_enhancement=False)
    assert sorted(playlist['name']) == ['Song 0', 'Song 1', 'Song 2']


def test_same_seed_gives_the_same_playlist():
    # The filler tracks and diversity exceptions are random; a seed fixes them.
    library = tracks(*[('Same Artist', f'Song {i}') for i in range(20)])

    def playlist_for(seed):
        engine = RecommendationEngine(random_seed=seed)
        engine.openai_client = None
        return list(engine.generate_mood_playlist(SAD, library, playlist_size=8, diversity_factor=0.5,
                                                  use_ai_enhancement=False)['name'])

    first_run, second_run = playlist_for(7), playlist_for(7)
    assert first_run == second_run
    assert len({tuple(playlist_for(seed)) for seed in range(10)}) > 1


def test_preferences_come_from_liked_tracks_only(engine):
    library = tracks(('A', 'Quiet'), ('B', 'Loud'))
    library['energy'] = [0.1, 0.9]
    engine.add_feedback(track_key('B', 'Loud'), 'B', 'happy', 1.0)
    engine.learn_from_liked_tracks(library)
    assert engine.user_preferences['energy'] == pytest.approx(0.9)

    engine.add_feedback(track_key('B', 'Loud'), 'B', 'happy', 0.0)
    engine.learn_from_liked_tracks(library)
    assert engine.user_preferences == {}


def test_reset_forgets_everything(engine):
    library = tracks(('A', 'One'))
    for _ in range(12):
        engine.add_feedback(track_key('A', 'One'), 'A', 'sad', 1.0)
    engine.learn_from_liked_tracks(library)
    assert engine.weights != engine.DEFAULT_WEIGHTS

    engine.reset_feedback()

    assert engine.weights == engine.DEFAULT_WEIGHTS
    assert not engine.user_preferences and not engine.feedback_data
