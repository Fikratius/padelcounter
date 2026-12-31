"""Secondary, causal local brightness-peak candidates for merged paddle/ball patches."""

import math

import cv2
import numpy as np

KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def peaks(frame, history):
    """Yield only newly bright, compact peaks. Search within a broad moving shape too."""
    if len(history) < 2:
        return
    before = history[0]
    delta = cv2.subtract(frame, before)
    # A broad bright object may swallow the moving ball's component. Split
    # it by looking for local maxima that are brighter than the nearby rim.
    top = cv2.morphologyEx(frame, cv2.MORPH_TOPHAT, KERNEL)
    bright = cv2.inRange(frame, 115, 255)
    signal = cv2.min(top, delta)
    maxima = cv2.bitwise_and(cv2.inRange(signal, 10, 255), bright)
    maxima = cv2.bitwise_and(
        maxima, cv2.compare(signal, cv2.dilate(signal, KERNEL), cv2.CMP_EQ)
    )
    points = cv2.findNonZero(maxima)
    if points is None:
        return
    xy = points[:, 0, :]
    scores = signal[xy[:, 1], xy[:, 0]]
    retained = []
    for ix in scores.argsort()[::-1][:30]:
        x, y = map(int, xy[ix])
        if any((x - u) ** 2 + (y - v) ** 2 < 16 for u, v in retained):
            continue
        if 3 <= x < frame.shape[1] - 3 and 3 <= y < frame.shape[0] - 3:
            patch = signal[y - 3 : y + 4, x - 3 : x + 4]
            local = cv2.threshold(
                patch, int(0.68 * float(scores[ix])), 255, cv2.THRESH_TOZERO
            )[1]
            m = cv2.moments(local)
            if m["m00"]:
                x += round(m["m10"] / m["m00"]) - 3
                y += round(m["m01"] / m["m00"]) - 3
        retained.append((x, y))
        yield x, y
        if len(retained) == 5:
            return


def features(frame, history, x, y):
    parts = []
    for plane in [frame, history[0], history[-1]]:
        patch = cv2.getRectSubPix(plane, (15, 15), (float(x), float(y)))
        parts.append(patch.astype(np.float32))
    now, old, last = parts
    values = []
    for p in [now, old, last, now - old, now - last]:
        values.extend([p[7, 7], p.max(), p.mean(), p.std()])
        for r in (1, 2, 4):
            crop = p[7 - r : 8 + r, 7 - r : 8 + r]
            values.extend([crop.mean(), crop.std(), crop.min(), crop.max()])
    for d in (1, 2, 3, 4, 6):
        for patch in [now, now - old]:
            directions = [
                patch[7 - d, 7],
                patch[7 + d, 7],
                patch[7, 7 - d],
                patch[7, 7 + d],
            ]
            values.extend(sorted(patch[7, 7] - v for v in directions))
    return values


def probability(feature):
    value = _BIAS
    for tree in _TREES:
        node = tree[0]
        while isinstance(node, tuple):
            key, threshold, left, right = node
            node = tree[left if float(feature[key]) <= threshold else right]
        value += node
    return 1 / (1 + math.exp(-value))


def patches(frame, history):
    for x, y in peaks(frame, history):
        p = probability(features(frame, history, x, y))
        if p >= 0.5:
            yield x, y, p


def choose(previous, primary, alternatives):
    """Prefer a bright separated spot above a broad moving blade when nearby support exists."""
    x, y, p = primary
    tracks = [(i + 1, u, v) for i, (u, v, q) in enumerate(previous[::-1]) if q > 0.65]
    if not tracks:
        return primary
    dt, u, v = tracks[0]
    if dt > 3:
        return primary
    expected = None
    if len(tracks) >= 2:
        gap, a, b = tracks[1]
        vx, vy = (u - a) / (gap - dt), (v - b) / (gap - dt)
        if math.hypot(vx, vy) < 48:
            expected = u + dt * vx, v + dt * vy
    # A second moving ball can have higher contrast. Preserve a reliable
    # incumbent if it still satisfies the last two real measurements.
    if expected is not None and p >= 0.80 and math.dist((x, y), expected) < 4 * dt:
        return primary
    eligible = []
    for a, b, c in alternatives:
        dist = math.hypot(a - u, b - v) / dt
        if not 0.65 < dist < 46:
            continue
        straight = expected is not None and math.dist((a, b), expected) < 5 * dt
        if p >= 0.85 and math.hypot(a - x, b - y) < 3:
            continue
        minimum = 0.54 if straight else 0.88
        if p > 0.85:
            minimum = max(minimum, 0.95)
        if c < minimum:
            continue
        score = c + (0.16 if straight else 0)
        eligible.append((straight, score, (a, b, c)))
    if not eligible:
        return primary
    # Prefer a continuation over a disjoint peak, even a brighter one.
    # Two equally plausible directions are not evidence for switching.
    eligible.sort(reverse=True)
    aligned, rank, best = eligible[0]
    for alternate, score, candidate in eligible[1:]:
        if aligned != alternate or rank - score > 0.10:
            break
        if math.dist(candidate[:2], best[:2]) >= 5:
            return primary
    return best


class Flight:
    """Associate measured peaks while two moving balls compete in one lens.

    Seed only on a coherent series from the primary detector. Extend with
    real measurements only. Never emit the extrapolated position itself.
    """

    def __init__(self):
        from collections import deque

        self.frame = -1
        self.samples = deque(maxlen=5)
        self.primary = deque(maxlen=3)

    def _prediction(self):
        if len(self.samples) < 2:
            return
        j, u, v = self.samples[-1]
        dt = self.frame - j
        if dt > 3:
            self.samples.clear()
            return
        # Secant velocity over a short window reduces single-pixel jitter.
        i, x, y = self.samples[0]
        vx, vy = (u - x) / (j - i), (v - y) / (j - i)
        speed = math.hypot(vx, vy)
        if not 0.6 < speed < 48:
            self.samples.clear()
            return
        return u + dt * vx, v + dt * vy, min(12, 3 + 0.22 * speed + 2 * (dt - 1))

    def update(self, primary, alternatives):
        self.frame += 1
        spots = list(alternatives)
        selected = choose(list(self.primary), primary, spots)
        prediction = self._prediction()
        self.primary.append(primary)
        if prediction is not None:
            x, y, radius = prediction
            options = []
            for candidate in [primary, *spots]:
                a, b, confidence = candidate
                distance = math.hypot(a - x, b - y)
                if confidence >= 0.54 and distance < radius:
                    options.append((distance, candidate))
            if options:
                best = min(options, key=lambda item: item[0])[1]
                # Avoid replacing an equally plausible primary detection.
                if primary[2] >= 0.65 and math.dist(primary[:2], best[:2]) < 3:
                    best = primary
                self.samples.append((self.frame, *best[:2]))
                return best
            return selected

        if len(self.primary) == 3:
            a, b, c = self.primary
            if min(a[2], b[2], c[2]) >= 0.65:
                residual = math.hypot(c[0] - 2 * b[0] + a[0], c[1] - 2 * b[1] + a[1])
                if residual < 4 and 1.2 < math.dist(a[:2], c[:2]) < 96:
                    self.samples.extend(
                        (self.frame - 2 + i, *q[:2]) for i, q in enumerate(self.primary)
                    )
        return selected


def refine_channel(root, k, meta, clock, data):
    """Return refined normalised (x, y, p), same shape as plai_luma.channel.

    Run on each of the four channels separately, before temporal filtering.
    The same function accepts a raw BallNet channel. It consumes no cross-lens
    data, contact labels, source coordinates, future frames or audio.
    """
    from collections import deque

    from benchmark.twin.proposals import decode

    names = {"C1.mp4", "C2.mp4", "C3.mp4", "C4.mp4", "video.json", "clock.json"}
    if root.name != "pixels" or {p.name for p in root.iterdir()} != names:
        raise ValueError("Expected isolated four-camera pixels")
    if (meta["width"], meta["height"], meta["fps"], meta["mount"]) != (
        640,
        400,
        30,
        1,
    ) or k not in range(4):
        raise ValueError("Expected one 640x400 net lens at 30 Hz")
    output = np.array(data, dtype=float, copy=True)
    if (
        output.shape != (meta["count"], 3)
        or not np.isfinite(output).all()
        or np.any(abs(output[:, 2] - 0.5) > 0.5)
        or np.any(abs(output[output[:, 2] > 0, :2] - 0.5) > 0.5)
    ):
        raise ValueError("Invalid normalised detector output")
    images = deque(maxlen=3)
    flight = Flight()
    for i, frame in decode(root, k, meta, clock):
        if frame is None:
            flight = Flight()
            images.clear()
            output[i] = (-1, -1, 0)
            continue
        x, y, p = output[i]
        raw = x * 640, y * 400, p
        search = flight.samples or any(q[2] > 0.65 for q in flight.primary)
        candidate = flight.update(raw, patches(frame, images) if search else ())
        if candidate is not raw:
            u, v, q = candidate
            output[i] = u / 640, v / 400, q
        images.append(frame)
    return output


# Fitted exclusively on synthetic training strokes (452710 + 100n, n in 0..13).
# Interior nodes: feature, threshold, left, right. Float leaves add to log odds.
# fmt: off
_BIAS=-2.643442490518967
_TREES=(
    ((96, 71.0, 1, 10), (39, 107.5, 2, 9), (108, 65.0, 3, 4), 0.12727731, (62, -12.5, 5, 8), (51, 24.3166561126709, 6, 7), 1.7145842, 0.17095028, 2.21251387, -0.18457784, (39, 117.5, 11, 14), (51, 39.63164710998535, 12, 13), 2.71864439, 1.38560786, (27, 100.5, 15, 18), (56, 37.31999969482422, 16, 17), 2.24187152, 0.50328052, 0.15232226),
    ((96, 50.0, 1, 10), (39, 111.5, 2, 7), (116, 98.0, 3, 4), 0.00879222, (67, 48.45292091369629, 5, 6), 0.48034554, -0.04033344, (44, 58.76543045043945, 8, 9), 0.70904646, -0.18891409, (32, 137.5, 11, 18), (58, -15.0, 12, 13), 0.19466609, (23, 116.5, 14, 15), 0.36765736, (67, 13.56064748764038, 16, 17), -0.00414739, 1.51466959, -0.06254573),
    ((88, 24.0, 1, 10), (47, 110.5, 2, 3), 0.3410722, (68, 41.55555725097656, 4, 5), -0.19622277, (51, 20.32810878753662, 6, 9), (112, 31.0, 7, 8), -0.08252203, 0.91913308, -0.08687447, (64, 46.0, 11, 14), (18, 54.52000045776367, 12, 13), 0.58477079, -0.07829309, (83, 29.0, 15, 18), (72, 25.079999923706055, 16, 17), -0.25119008, 0.25113944, 0.3051115),
    ((88, 19.0, 1, 12), (47, 109.5, 2, 5), (116, 58.0, 3, 4), -0.0927863, 0.35235392, (68, 44.44444274902344, 6, 7), -0.19081427, (62, -16.5, 8, 9), -0.11989095, (28, 90.04938507080078, 10, 11), 0.04895589, 0.67052566, (23, 137.5, 13, 16), (89, 63.0, 14, 15), 0.06408346, 0.26149989, (68, 38.0, 17, 18), -0.16471325, 0.22348323),
    ((27, 117.5, 1, 8), (97, 87.0, 2, 7), (35, 19.558011054992676, 3, 4), 0.19610146, (51, 17.34160327911377, 5, 6), 0.23517205, -0.07631777, 0.22488421, (68, 41.55555725097656, 9, 12), (88, 36.0, 10, 11), -0.19075644, -0.03990916, (112, 45.0, 13, 14), -0.11592331, (62, -33.5, 15, 18), (89, 38.0, 16, 17), -0.1130523, 0.21908261, 0.54032951),
    ((88, 10.0, 1, 10), (47, 105.5, 2, 3), 0.20391294, (112, 83.0, 4, 5), -0.17422869, (32, 124.5, 6, 9), (51, 30.64486789703369, 7, 8), 0.40457521, -0.04731458, -0.15261828, (58, -12.0, 11, 16), (39, 85.5, 12, 13), 0.17744788, (34, 55.393333435058594, 14, 15), 0.32843582, -0.06605855, (97, 86.0, 17, 18), 0.06605154, 0.24918696),
    ((64, 57.0, 1, 8), (18, 59.0, 2, 5), (78, -31.5, 3, 4), 0.30401032, -0.13808147, (88, 51.0, 6, 7), -0.18313677, 0.00562881, (62, -21.5, 9, 16), (88, 29.0, 10, 11), -0.11125202, (84, 31.0, 12, 15), (66, 1.346666693687439, 13, 14), 0.19397508, 0.0039561, -0.07874226, (67, 48.45292091369629, 17, 18), 0.21505784, -0.0436989),
    ((96, 16.0, 1, 10), (39, 114.5, 2, 7), (88, 14.0, 3, 6), (112, 75.0, 4, 5), -0.08501189, 0.22002784, 0.29133483, (112, 83.0, 8, 9), -0.17809514, 0.00958451, (62, -14.5, 11, 16), (2, 58.46000099182129, 12, 13), 0.20330114, (97, 104.0, 14, 15), -0.06742639, 0.07935193, (101, 82.0, 17, 18), 0.02934031, 0.23031302),
    ((64, 57.0, 1, 6), (18, 61.64444351196289, 2, 3), 0.10037047, (88, 34.0, 4, 5), -0.18032168, -0.03283983, (51, 28.788040161132812, 7, 14), (105, 46.0, 8, 9), -0.14488247, (12, 115.82716369628906, 10, 13), (100, 96.0, 11, 12), 0.07737605, 0.20778435, 0.46807412, (113, 110.0, 15, 16), -0.10858289, (31, 188.5, 17, 18), 0.149987, -0.04571247),
    ((64, 46.0, 1, 6), (23, 83.5, 2, 5), (40, 88.87999725341797, 3, 4), 0.1720139, -0.09448387, -0.17403102, (62, -10.5, 7, 14), (89, 50.0, 8, 9), -0.10284155, (66, 1.346666693687439, 10, 13), (83, 29.0, 11, 12), -0.16597432, 0.13700117, -0.03802158, (67, 45.80556106567383, 15, 16), 0.18989731, (4, 191.0, 17, 18), -0.13944807, 0.2886173),
    ((88, 7.0, 1, 6), (112, 73.0, 2, 3), -0.14503233, (35, 26.449243545532227, 4, 5), 0.25470954, -0.02288631, (71, 15.5, 7, 8), -0.20381592, (74, -9.0, 9, 16), (83, 34.0, 10, 13), (4, 149.55555725097656, 11, 12), -0.26032141, 0.0234181, (51, 21.007476806640625, 14, 15), 0.22067702, 0.00534236, (68, 29.22222137451172, 17, 18), -0.15907782, 0.19823514),
    ((71, 50.5, 1, 6), (69, 16.996004104614258, 2, 3), -0.1905598, (2, 70.23555755615234, 4, 5), 0.25876646, -0.1249186, (112, 105.0, 7, 18), (51, 19.690646171569824, 8, 15), (87, 33.0, 9, 12), (8, 71.65999984741211, 10, 11), -0.43420639, 0.07461235, (78, -56.5, 13, 14), 0.26226051, 0.04120656, (25, 23.931669235229492, 16, 17), 0.00893689, -0.11547212, 0.15163342),
    ((23, 115.5, 1, 16), (51, 27.49372100830078, 2, 9), (19, 44.7850227355957, 3, 8), (97, 94.0, 4, 7), (41, 4.526714324951172, 5, 6), 0.17356634, -0.03403649, 0.15944709, 0.35900301, (113, 117.0, 10, 15), (84, -27.0, 11, 12), 0.16999921, (35, 20.238500595092773, 13, 14), 0.12869362, -0.10475779, 0.08411269, (68, 43.22222137451172, 17, 18), -0.14957316, 0.06464727),
    ((96, 5.0, 1, 6), (32, 91.5, 2, 5), (112, 67.0, 3, 4), -0.07067146, 0.16760421, -0.16635755, (41, 5.559999465942383, 7, 8), 0.16588247, (34, 56.65777778625488, 9, 12), (87, 34.0, 10, 11), -0.08645579, 0.18541289, (35, 48.55532455444336, 13, 16), (80, 22.0, 14, 15), -0.01295172, -0.17307326, (8, 91.83999633789062, 17, 18), 0.31245808, 0.02552449),
    ((73, 16.872509956359863, 1, 2), -0.16410495, (97, 17.0, 3, 4), -0.13366273, (74, -11.0, 5, 12), (82, 26.0, 6, 9), (80, -33.0, 7, 8), 0.31543864, -0.08774711, (8, 80.93999862670898, 10, 11), 0.14889058, -0.01387315, (66, -0.5155555605888367, 13, 16), (24, 102.95999908447266, 14, 15), 0.19206839, 0.65489892, (39, 173.5, 17, 18), 0.09808329, -0.14148301),
    ((71, 19.5, 1, 2), -0.18397468, (97, 18.0, 3, 6), (29, 21.208134651184082, 4, 5), 0.02769024, -0.16569167, (84, 31.0, 7, 14), (81, 5.0, 8, 11), (6, 132.5, 9, 10), -0.0642533, 0.09645887, (83, 32.0, 12, 13), -0.03839638, 0.11122455, (89, 107.0, 15, 18), (17, 125.5, 16, 17), -0.52797227, -0.15346029, 0.01352557),
    ((71, 15.5, 1, 2), -0.1882032, (62, -18.5, 3, 14), (66, 0.54666668176651, 4, 9), (31, 187.5, 5, 8), (7, 180.5, 6, 7), 0.01705548, 0.22894787, -0.06146643, (18, 51.0533332824707, 10, 13), (39, 136.5, 11, 12), -0.03114653, 0.47185121, -0.09279954, (100, 88.0, 15, 18), (5, 11.28694200515747, 16, 17), 0.15248386, -0.01686652, 0.17439215),
    ((71, 15.5, 1, 2), -0.18406089, (112, 97.0, 3, 16), (51, 18.692252159118652, 4, 9), (87, 36.0, 5, 6), -0.11152727, (78, -46.5, 7, 8), 0.22676837, 0.01299525, (78, -110.5, 10, 13), (62, -114.5, 11, 12), -0.06338508, 0.12773264, (86, 54.0, 14, 15), -0.03843659, -0.16192624, (6, 130.5, 17, 18), 0.04497189, 0.21900771),
    ((97, 18.0, 1, 2), -0.12851358, (27, 192.5, 3, 14), (108, -20.0, 4, 7), (96, -13.0, 5, 6), 0.99319193, 0.16767887, (7, 189.5, 8, 11), (51, 21.524895668029785, 9, 10), 0.05071195, -0.05283278, (39, 190.5, 12, 13), 0.12453568, -0.03545651, (35, 53.248443603515625, 15, 16), -0.15727365, (64, 91.0, 17, 18), -0.13101053, 0.20588548),
    ((71, 15.5, 1, 2), -0.17799902, (84, 53.0, 3, 18), (81, 5.0, 4, 11), (0, 107.5, 5, 8), (98, 18.0, 6, 7), -0.05285719, 0.42194912, (6, 132.5, 9, 10), -0.08262164, 0.03839833, (84, 13.0, 12, 15), (66, 0.8666666746139526, 13, 14), 0.14238228, 0.02587358, (92, 112.0, 16, 17), -0.05048642, 0.15348375, -0.18365803),
    ((73, 20.861448287963867, 1, 4), (21, 9.309493064880371, 2, 3), 0.04361422, -0.15844459, (51, 23.970361709594727, 5, 12), (78, -93.5, 6, 7), 0.20923294, (6, 103.5, 8, 11), (83, 32.0, 9, 10), -0.2316914, 0.04213652, 0.1777211, (2, 76.21778106689453, 13, 18), (108, 24.0, 14, 17), (6, 70.5, 15, 16), 0.45869829, -0.00273793, 0.00941996, -0.04880771),
    ((41, 5.559999465942383, 1, 4), (67, 50.613759994506836, 2, 3), 0.1388934, -0.1537378, (69, 12.945279121398926, 5, 6), -0.15031951, (66, 0.4577777683734894, 7, 14), (51, 23.47370147705078, 8, 11), (3, 44.37631607055664, 9, 10), 0.04926345, 0.34559128, (96, 71.0, 12, 13), 0.04795727, -0.09393956, (18, 59.0, 15, 18), (17, 119.5, 16, 17), -0.09849789, 0.13841981, -0.07238014),
    ((23, 152.5, 1, 16), (80, 35.0, 2, 15), (82, 26.0, 3, 8), (8, 66.95999908447266, 4, 5), -0.33604644, (47, 93.5, 6, 7), 0.13555902, -0.03111724, (51, 20.176325798034668, 9, 12), (3, 46.01364326477051, 10, 11), 0.09670418, 0.35131042, (108, 45.0, 13, 14), 0.17308065, -0.00846535, -0.13454009, (72, 30.280000686645508, 17, 18), -0.10888176, 0.15158897),
    ((105, 23.0, 1, 2), -0.11861102, (84, 20.0, 3, 14), (100, 103.0, 4, 11), (96, 71.0, 5, 8), (39, 189.5, 6, 7), 0.04423431, -0.10418219, (16, 74.5, 9, 10), -0.12913261, 0.03632586, (51, 32.23698425292969, 12, 13), 0.16803446, 0.01781579, (92, 112.0, 15, 18), (56, 20.0, 16, 17), -0.04728696, -0.20614513, 0.07954386),
    ((71, 12.5, 1, 2), -0.17027586, (85, 46.0, 3, 16), (81, 6.0, 4, 9), (67, 54.916250228881836, 5, 8), (75, 99.5, 6, 7), -0.07650534, 0.04319334, -0.14945272, (89, 63.0, 10, 13), (80, -12.0, 11, 12), 0.24193435, -0.02222248, (38, 93.5, 14, 15), 0.08246432, 0.39127273, (89, 123.0, 17, 18), -0.12025532, 0.09837301),
    ((27, 192.5, 1, 18), (7, 189.5, 2, 11), (33, 88.5, 3, 4), 0.19153479, (17, 124.5, 5, 8), (78, -32.5, 6, 7), -0.15635853, 0.02592761, (2, 61.46000099182129, 9, 10), 0.11659782, -0.02839684, (112, 4.0, 12, 13), -0.05678295, (60, 37.51852035522461, 14, 17), (96, 66.0, 15, 16), 0.22461831, 0.07091865, -0.02775882, -0.09404084),
    ((73, 7.955777883529663, 1, 2), -0.16838637, (81, 95.0, 3, 18), (80, -30.0, 4, 11), (78, -75.5, 5, 8), (81, -23.0, 6, 7), 0.0712117, 0.43475684, (112, -5.0, 9, 10), -0.10071296, 0.11953818, (105, 44.0, 12, 15), (21, 18.569854736328125, 13, 14), -0.03335895, -0.16313205, (30, 73.5, 16, 17), 0.00264991, 0.16310729, -0.2680317),
    ((39, 193.5, 1, 16), (7, 207.5, 2, 15), (96, 71.0, 3, 10), (78, -93.5, 4, 7), (68, 81.11111450195312, 5, 6), 0.17463788, -0.1038958, (39, 146.5, 8, 9), 0.03156676, -0.08851243, (100, 90.0, 11, 12), -0.14033001, (51, 31.24471950531006, 13, 14), 0.08969033, -0.09366706, 0.11757942, (35, 19.558011054992676, 17, 18), 0.44978177, -0.09437003),
    ((97, 13.0, 1, 2), -0.09563591, (35, 48.55532455444336, 3, 12), (31, 191.5, 4, 11), (80, 13.0, 5, 8), (60, 37.51852035522461, 6, 7), 0.04713004, -0.08001628, (89, 123.0, 9, 10), -0.09545759, 0.13592938, -0.10502768, (51, 32.02697563171387, 13, 14), 0.17087388, (2, 92.81777954101562, 15, 18), (108, 40.0, 16, 17), 0.29204159, -0.00843506, -0.10147875),
    ((41, 3.196497082710266, 1, 2), 0.09029868, (78, -88.5, 3, 12), (67, 26.27939796447754, 4, 5), 0.13551764, (80, -7.0, 6, 9), (32, 110.5, 7, 8), 0.03673541, 0.30825567, (93, 138.0, 10, 11), -0.08072845, 0.16514915, (5, 30.986655235290527, 13, 18), (89, 63.0, 14, 17), (112, 83.0, 15, 16), -0.06266675, 0.10725853, 0.10343085, -0.09816968),
    ((81, 59.0, 1, 16), (89, 77.0, 2, 13), (96, 71.0, 3, 10), (66, -0.3377777636051178, 4, 7), (89, 11.0, 5, 6), -0.05480717, 0.09781623, (5, 10.097059726715088, 8, 9), 0.07797091, -0.04274762, (78, -19.5, 11, 12), -0.13709391, 0.09206624, (5, 28.40817928314209, 14, 15), 0.17066496, 0.02776894, (97, 125.0, 17, 18), -0.19980705, 0.05968793),
    ((81, 95.0, 1, 18), (89, 111.0, 2, 15), (85, 48.0, 3, 10), (67, 45.80556106567383, 4, 7), (78, -119.5, 5, 6), 0.14142372, 0.00277467, (37, 20.43478012084961, 8, 9), -0.13334877, 0.04268586, (35, 54.08352088928223, 11, 12), -0.15189127, (89, 74.0, 13, 14), -0.11661584, 0.21232159, (31, 223.5, 16, 17), 0.08858045, -0.1654805, -0.25236243),
)
# fmt: on


def _lens(args):
    cv2.setNumThreads(1)
    return refine_channel(*args)


def refine_quartet(root, meta, record):
    """Refine four isolated lenses before net-stream applies temporal support."""
    import json
    from concurrent.futures import ProcessPoolExecutor

    clock = json.loads((root / "clock.json").read_bytes())
    base = np.asarray(record["frames"], dtype=float)
    if len(clock) != 4 or base.shape != (meta["count"], 4, 3):
        raise ValueError("Expected four detector streams and matching clocks")
    inputs = [(root, k, meta, clock[k], base[:, k, :]) for k in range(4)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        refined = np.stack(list(pool.map(_lens, inputs)), axis=1)
    active = refined[:, :, 2] > 0
    changed = active & (refined != base).any(axis=2)
    empty = base[:, :, 2] == 0
    summary = {
        "schema": "quartet-peak-review-v1",
        "addedByCamera": (changed & empty).sum(axis=0).tolist(),
        "replacedByCamera": (changed & ~empty).sum(axis=0).tolist(),
        "scoreEligible": False,
    }
    return dict(record, frames=refined.tolist()), summary
