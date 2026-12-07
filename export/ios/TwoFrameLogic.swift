import Foundation

// The second learned forward-collision model on the phone, the "two-frame" model (Settings → "Mô hình va chạm" →
// "Hai khung"): everything that needs no Core ML. Foundation only (tested in ios/tests/twoframe). The Core ML part is
// TwoFrameCollisionModel.swift; the contract is eval/results/edge/zwager_coreml.json.
//
//   frames      a decision every 0.1 s: at 30 fps every 3rd frame n, with previous = frame n - 3; other rates
//               step = max(1, round(fps / 10)) frames (TwoFramePairing)
//   mask        256 x 144, 0 / 255: the filled boxes of the cars, trucks, buses, motorbikes and bicycles the app's own
//               detector found on the same frame as `current` (TwoFrameMask); when detection skipped that frame, the
//               newest boxes only if they are at most one decision old, else the decision is skipped (TwoFrameMaskUse)
//   risk        the graph's risk is raw; thresholds apply to 0.2 r[n-2] + 0.3 r[n-1] + 0.5 r[n] (TwoFrameSmoother)
//   thresholds  this model's own ("Ngưỡng cảnh báo (hai khung)" 0.189, "Ngưỡng nguy hiểm (hai khung)" 0.506, the
//               operating points with box masks); the 0.90 confidence bar and 0.971 are the video model's only

enum CollisionModelKind: String, CaseIterable {
    case video16 = "video16"      // VideoMAE ViT-S student: 16 frames at 8 fps (LearnedCollisionModel.swift), the default
    case twoFrame = "two_frame"   // two frames 0.1 s apart + the detector's vehicle mask (TwoFrameCollisionModel.swift)
    var vi: String { self == .video16 ? "Video 16 khung" : "Hai khung" }
    static let defaultsKey = "settings.collisionModel"
}

// The smoothed risk the benchmark, the site and the thresholds use (fcw_lab.smooth): weights 0.2, 0.3, 0.5 over the
// last three decisions; the first reading is itself, the second (0.3 r[0] + 0.5 r[1]) / 0.8. A new source or a seek
// resets it (`reset`); so does a hole in the readings longer than `resetGap` (older readings no longer belong to the
// moment being judged).
struct TwoFrameSmoother {
    static let weights = (0.2, 0.3, 0.5)
    var resetGap = 0.45                      // s: two missed 10 Hz decisions, or one missed 5 Hz decision, are bridged
    private(set) var previous: [Double] = [] // up to two raw readings before the next one, oldest first
    private(set) var lastT: Double?

    mutating func reset() { previous = []; lastT = nil }

    mutating func add(_ raw: Double, t: Double) -> Double {
        if let last = lastT, t-last > resetGap || t < last { previous = [] }
        lastT = t
        let w = Self.weights
        let s: Double
        switch previous.count {
        case 0: s = raw
        case 1: s = (w.1*previous[0]+w.2*raw)/(w.1+w.2)
        default: s = w.0*previous[previous.count-2]+w.1*previous[previous.count-1]+w.2*raw
        }
        previous.append(raw)
        if previous.count > 2 { previous.removeFirst(previous.count-2) }
        return s
    }
}

// Which camera frames become the model's `previous` and `current`. Times are logic time (the camera clock live, PTS in
// replay). The first frame after a start is grid frame 0 (kept as `previous` only); from then on every `step`-th frame
// is a grid frame: it is `current` of a decision whose `previous` is the grid frame before it, and is kept as the next
// decision's `previous` (one resize per grid frame).
//
// `stride` 2 (a model that cannot keep 10 Hz): a decision only at every other grid frame, i.e. every 0.2 s, its pair
// still one step (0.1 s) apart.
struct TwoFramePairing {
    static let decisionHz = 10.0
    var stride = 1
    private(set) var step = 3                 // frames between `previous` and `current`
    private(set) var frameInterval: Double?   // median of the recent frame intervals
    private(set) var gridIndex = 0            // grid frames since the last start
    private var intervals: [Double] = []
    private var lastT: Double?
    private var lastGridT: Double?

    struct Offer: Equatable {
        var grid = false       // render this frame: it is a grid frame
        var decide = false     // run the model on (previous grid frame, this frame)
        var restarted = false  // the grid started again here (first frame, a gap, time going back): reset the smoothing
        var spacing = 0.0      // s between `previous` and this frame (when decide)
    }

    // Python's round (half to even), as the contract's step = max(1, round(fps / 10)).
    // A measured rate is never exactly 15 or 25 fps: within 0.03 of a half the ratio counts as that half (15 fps -> 2
    // frames, 25 fps -> 2 frames), so timestamp noise does not make the step flip.
    static func step(fps: Double) -> Int {
        let x = fps/decisionHz, low = x.rounded(.down)
        if abs(x-low-0.5) < 0.03 { return max(1, Int(low)+(Int(low) % 2 == 0 ? 0 : 1)) }
        return max(1, Int(x.rounded()))
    }
    // The time between two decisions at the current frame rate and stride.
    var decisionInterval: Double { Double(step*stride)*(frameInterval ?? 1/(Self.decisionHz*Double(step))) }
    // The time between two grid frames (the pair spacing).
    var gridInterval: Double { Double(step)*(frameInterval ?? 1/(Self.decisionHz*Double(step))) }

    mutating func reset() { intervals = []; lastT = nil; lastGridT = nil; gridIndex = 0; frameInterval = nil }

    mutating func offer(t: Double) -> Offer {
        guard let last = lastT, let lastGrid = lastGridT else { return start(t) }
        let dt = t-last
        // Time went back, or no frame for 0.5 s (or 5 frame intervals): what was kept is not 0.1 s before what follows.
        if dt <= 0 || dt > max(0.5, 5*(frameInterval ?? 0.1)) { return start(t) }
        lastT = t
        intervals.append(dt)
        if intervals.count > 9 { intervals.removeFirst() }
        let fi = intervals.sorted()[intervals.count/2]
        frameInterval = fi
        step = Self.step(fps: 1/fi)
        // The frame nearest to one step after the last grid frame (a dropped frame does not shift the grid by a frame).
        let target = Double(step)*fi
        guard t-lastGrid >= target-fi/2 else { return Offer() }
        let spacing = t-lastGrid
        lastGridT = t
        gridIndex += 1
        // A pair much further apart than a step (frames were dropped) is not what the model was trained on: no decision.
        let paired = spacing <= 1.5*target+1e-9
        let due = stride <= 1 || gridIndex % stride == stride-1
        return Offer(grid: true, decide: paired && due, restarted: false, spacing: spacing)
    }

    private mutating func start(_ t: Double) -> Offer {
        let keep = frameInterval
        reset()
        frameInterval = keep; if let k = keep { step = Self.step(fps: 1/k) }
        lastT = t; lastGridT = t
        return Offer(grid: true, decide: false, restarted: true, spacing: 0)
    }
}

// The vehicle mask: 256 x 144, one byte per cell, 0 or 255, no anti-aliasing, the frame's own geometry
// (x * 256 / width, y * 144 / height). Same arithmetic as the export's box masks (export/zwager_coreml.py `masks`:
// boxes on the 640 x 360 frame rounded to whole pixels, filled, then cv2.resize INTER_NEAREST to 256 x 144).
enum TwoFrameMask {
    static let width = 256, height = 144, refWidth = 640, refHeight = 360
    // The app detector's classes (BDD100K, Detection.classNames): car 2, truck 3, bus 4, motorbike 6, bicycle 7.
    // Not people or riders: the model was trained with COCO car / truck / bus / motorcycle / bicycle.
    static let vehicleClasses: Set<Int> = [2, 3, 4, 6, 7]

    struct Box: Equatable { var x0, y0, x1, y1: Double } // pixels of the frame, origin top-left

    static func rasterise(_ boxes: [Box], frameWidth: Double, frameHeight: Double) -> [UInt8] {
        var m = [UInt8](repeating: 0, count: width*height)
        guard frameWidth > 0, frameHeight > 0 else { return m }
        func px(_ v: Double, _ scale: Double, _ limit: Int) -> Int { // box edge on the 640 x 360 frame, whole pixels
            let r = (v*scale).rounded(.toNearestOrEven)
            return r.isFinite ? min(limit, max(0, Int(r))) : 0
        }
        for b in boxes {
            let x0 = px(b.x0, Double(refWidth)/frameWidth, refWidth), x1 = px(b.x1, Double(refWidth)/frameWidth, refWidth)
            let y0 = px(b.y0, Double(refHeight)/frameHeight, refHeight), y1 = px(b.y1, Double(refHeight)/frameHeight, refHeight)
            guard x1 > x0, y1 > y0 else { continue }
            // Nearest resize: mask cell c reads pixel floor(c * 640 / 256), so the cells c with x0 <= c * 2.5 < x1.
            let cx0 = (x0*width+refWidth-1)/refWidth, cx1 = (x1*width+refWidth-1)/refWidth
            let cy0 = (y0*height+refHeight-1)/refHeight, cy1 = (y1*height+refHeight-1)/refHeight
            guard cx1 > cx0, cy1 > cy0 else { continue }
            for y in cy0..<cy1 { for x in cx0..<cx1 { m[y*width+x] = 255 } }
        }
        return m
    }

    static func coverage(_ m: [UInt8]) -> Double { m.isEmpty ? 0 : Double(m.reduce(0) { $0+($1 > 0 ? 1 : 0) })/Double(m.count) }
}

// Which boxes may make the mask of a decision whose `current` frame is at time `frameT`. The mask changes the risk
// directly (the network sees the picture and the flow only inside it), so old boxes are not used:
//   fresh   detection ran on the same frame as `current`
//   recent  detection skipped that frame; the newest boxes are at most one decision (one grid step) old
//   skip    no boxes yet, or older than that: the decision is not made (the smoothed risk keeps its last value until
//           the arbiter finds it too old and the TTC rule decides)
enum TwoFrameMaskUse: String {
    case fresh, recent, skip
    static func decide(frameT: Double, boxesT: Double?, gridInterval: Double) -> TwoFrameMaskUse {
        guard let b = boxesT, b.isFinite else { return .skip }
        let age = frameT-b
        if abs(age) < 1e-6 { return .fresh }
        // Half a frame of slack at 30 fps for timestamp jitter; boxes from after the frame are never used.
        return age > 0 && age <= gridInterval+0.017 ? .recent : .skip
    }
}

// Decision rate: 10 Hz when one prediction fits well inside 0.1 s, else a decision every 0.2 s (the pair stays 0.1 s
// apart). With hysteresis so a latency near the limit does not make the rate flip.
enum TwoFrameRate {
    static let slowAboveMs = 85.0, fastBelowMs = 65.0
    static func stride(latencyMs: Double?, current: Int) -> Int {
        guard let l = latencyMs, l.isFinite else { return current }
        if l > slowAboveMs { return 2 }
        if l < fastBelowMs { return 1 }
        return current
    }
}

// Per-model thresholds. The alert engine, the learned gate, the border and the heat map all read the risk levels from
// `alerts.fcwRiskWarning` / `alerts.fcwRiskDanger`; with the two-frame model selected those two are this model's own
// (the engineer's "Ngưỡng cảnh báo (hai khung)" / "Ngưỡng nguy hiểm (hai khung)"), so the gate's confidence bar and
// danger level, the engine's grading and the trajectory events' level all move together. Nothing else changes.
extension ThresholdSet {
    func forCollisionModel(_ kind: CollisionModelKind) -> ThresholdSet {
        guard kind == .twoFrame else { return self }
        var s = self
        s.alerts.fcwRiskWarning = twoFrameWarn
        s.alerts.fcwRiskDanger = max(twoFrameWarn, twoFrameDanger)
        return s
    }
}

enum TwoFrameScale {
    // A two-frame risk expressed on the video model's warning scale, for the one consumer that compares a risk with the
    // video model's own warning level (the heat map's gate and strength): r / warn(two-frame) * warn(video), so
    // "at or above this model's warning level" and the strength 0.25 + 0.75 * min(1, risk / warn) are unchanged.
    static func onWarningScale(_ risk: Double, modelWarn: Double, engineWarn: Double) -> Double {
        guard risk.isFinite, modelWarn > 0 else { return 0 }
        return risk/modelWarn*engineWarn
    }
}
