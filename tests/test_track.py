import numpy as np

from lucas_kunade import find_points, track


def squares():
    image = np.zeros((200, 200), np.uint8)
    for y in (40, 100):
        for x in (40, 100):
            image[y:y + 30, x:x + 30] = 255
    return image


def test_tracks_a_known_shift():
    old = squares()
    new = np.roll(old, (3, 5), axis=(0, 1))  # 3 down, 5 right
    good_new, good_old = track(old, new, find_points(old))
    assert len(good_new) > 0
    assert np.allclose(np.median(good_new - good_old, axis=0), [5, 3], atol=0.5)


def test_nothing_to_track_on_a_blank_picture():
    blank = np.zeros((100, 100), np.uint8)
    assert track(blank, blank, find_points(blank)) == (None, None)
