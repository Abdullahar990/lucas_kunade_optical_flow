import sys

import cv2
import numpy as np

feature_params = dict(
    maxCorners=100,
    qualityLevel=0.3,
    minDistance=7,
    blockSize=7
)

lk_params = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
)


def find_points(gray):
    return cv2.goodFeaturesToTrack(gray, mask=None, **feature_params)


def track(old_gray, frame_gray, p0):
    """Return (new, old) positions of the points still tracked, or (None, None)."""
    if p0 is None or len(p0) == 0:
        return None, None

    # Calculate optical flow
    p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **lk_params)

    if p1 is None or st is None:
        return None, None

    return p1[st == 1], p0[st == 1]


def main():
    cap = cv2.VideoCapture(0)

    ret, old_frame = cap.read()
    if not ret:
        cap.release()
        sys.exit("Could not read from the webcam.")
    old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)

    p0 = find_points(old_gray)

    mask = np.zeros_like(old_frame)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        good_new, good_old = track(old_gray, frame_gray, p0)
        if good_new is None:
            break

        for i, (new, old) in enumerate(zip(good_new, good_old)):
            a, b = new.ravel()
            c, d = old.ravel()
            mask = cv2.line(mask, (int(a), int(b)), (int(c), int(d)), color=(0, 255, 0), thickness=2)
            frame = cv2.circle(frame, (int(a), int(b)), 5, (0, 0, 255), -1)

        img = cv2.add(frame, mask)
        cv2.imshow('Lucas-Kanade Optical Flow', img)

        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

        old_gray = frame_gray.copy()
        p0 = good_new.reshape(-1, 1, 2)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
