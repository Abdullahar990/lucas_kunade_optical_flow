# Lucas-Kanade optical flow

Tracks points in the webcam picture with the Lucas-Kanade method and draws their paths.

**More:** https://m-abdullah-ab.vercel.app/notebooks

![Tracked paths on a synthetic moving picture](output.png)

The picture is the tracking code run on generated, shifted squares, not on webcam frames.

## Run it

```sh
pip install -r requirements.txt
python lucas_kunade.py
```

Press `q` to quit.

## Tests

```sh
pip install pytest
pytest
```

Tested: tracking of a known shift on a generated picture. Not tested: the webcam and the window.

## Limits

- Needs a webcam.
- Points are chosen once, on the first frame. The program closes when all of them are lost, or at once if it finds none.
