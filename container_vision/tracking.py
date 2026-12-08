"""IoU association and temporal ISO-valid consensus."""

from collections import Counter, deque

def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    area = max(0, x1 - x0) * max(0, y1 - y0)
    aa = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    bb = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return area / (aa + bb - area) if aa + bb > area else 0.0

class ConsensusTracker:
    """Greedy one-to-one IoU association and checksum-valid temporal voting."""

    def __init__(self, threshold=0.3, max_age=10, window=7, min_votes=3):
        self.threshold, self.max_age = threshold, max_age
        self.window, self.min_votes = window, min_votes
        self.tracks = {}
        self.next_id = 1

    def associate(self, frame_index, detections):
        """Assign IDs from detector geometry before OCR; do not add any vote."""
        for track_id in list(self.tracks):
            if frame_index - self.tracks[track_id]["seen"] > self.max_age:
                del self.tracks[track_id]
        candidates = sorted(
            ((iou(track["box"], item["box"]), track_id, index)
             for track_id, track in self.tracks.items()
             for index, item in enumerate(detections)), reverse=True)
        assignments, assigned_tracks, assigned_items = {}, set(), set()
        for overlap, track_id, index in candidates:
            if overlap < self.threshold:
                break
            if track_id not in assigned_tracks and index not in assigned_items:
                assignments[index] = (track_id, overlap)
                assigned_tracks.add(track_id)
                assigned_items.add(index)
        results = []
        for index, item in enumerate(detections):
            assignment = assignments.get(index)
            if assignment is None:
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id] = {"box": item["box"], "seen": frame_index,
                                         "votes": deque(maxlen=self.window),
                                         "confirmed": "", "last_ocr_frame": None,
                                         "last_ocr_result": None, "confirmed_result": None,
                                         "candidate_results": {}}
                overlap = None
            else:
                track_id, overlap = assignment
            track = self.tracks[track_id]
            track["box"], track["seen"] = item["box"], frame_index
            results.append({**item, "track_id": track_id, "association_iou": overlap})
        return results

    def observe(self, item, frame_index, sticky=False):
        """Count one genuine OCR result; cached results never call this method."""
        track = self.tracks[item["track_id"]]
        previous = track["confirmed"]
        observed = item.get("normalized") if item.get("iso_valid") else ""
        conflict = bool(sticky and previous and observed and observed != previous)
        if conflict:
            track["votes"].clear()
            track["confirmed"] = ""
            track["confirmed_result"] = None
            track["candidate_results"].clear()
        # A blurred/partial recheck cannot disprove a confirmed code. Keep it
        # visible while this track is associated; expiry or a different valid
        # code ends the cached consensus.
        track["last_ocr_frame"] = frame_index
        track["last_ocr_result"] = {key: item.get(key) for key in
            ("layout", "layout_reason", "raw", "normalized", "confidence",
             "iso_valid", "abstained")}
        if observed:
            track["candidate_results"][observed] = track["last_ocr_result"]
        track["votes"].append(observed or "")
        votes = Counter(value for value in track["votes"] if value)
        winner, count = votes.most_common(1)[0] if votes else ("", 0)
        if sticky:
            if not track["confirmed"] and count >= self.min_votes:
                track["confirmed"] = winner
                track["confirmed_result"] = track["candidate_results"][winner]
            elif track["confirmed"] and observed == track["confirmed"]:
                track["confirmed_result"] = track["candidate_results"][observed]
            consensus = track["confirmed"]
        else:
            consensus = winner if count >= self.min_votes else ""
        return {**item, "consensus": consensus, "consensus_votes": count,
                "ocr_cached": False, "consensus_invalidated": conflict}

    def cached(self, item):
        track = self.tracks[item["track_id"]]
        if not track["confirmed"] or track["confirmed_result"] is None:
            raise ValueError("Cannot use OCR cache before consensus")
        votes = Counter(value for value in track["votes"] if value)
        return {**item, **track["confirmed_result"], "ocr_calls": 0,
                "consensus": track["confirmed"],
                "consensus_votes": votes[track["confirmed"]],
                "ocr_cached": True, "consensus_invalidated": False}

    def update(self, frame_index, detections):
        results = []
        for item in self.associate(frame_index, detections):
            # Invalid/uncertain readings still occupy a time step, so stale
            # valid votes cannot confirm a code after several bad crops.
            results.append(self.observe(item, frame_index))
        return results
