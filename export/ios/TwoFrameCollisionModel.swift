import CoreImage
import CoreML
import CoreVideo
import Foundation
import ImageIO
import QuartzCore

// The two-frame collision model on the phone (Settings → "Mô hình va chạm" → "Hai khung"): two ResNet18 on a frame
// and the optical flow from the frame 0.1 s before it, both seen only inside a vehicle mask, with four time-horizon
// heads. Core ML FP16, `zwager_horizons_fp16.mlpackage` (bundled). Contract: eval/results/edge/zwager_coreml.json;
// the frame pairing, mask, smoothing and thresholds are in TwoFrameLogic.swift (Foundation only, tested).
//
// What the package expects:
//   `previous`, `current`  images 640 x 360 (BGRA buffers), the whole upright frame squashed, one grid step apart
//   `mask`                 image 256 x 144, one component, 0 / 255: the detector's vehicle boxes on `current`
//   outputs                `risk` [1] (raw), `horizons` [4], `heat` [1, 18, 32] (already the drawing grid)
// Gray conversion, optical flow, resizes and normalisation are inside the graph.
//
// Threads: `feed` and `noteDetections` run on the camera queue (frame -> 640 x 360, mask), the prediction on this
// class's own serial queue. A decision that finds the previous prediction still running is skipped and counted; the
// camera queue never waits (except in deterministic replay, `synchronous`).
//
// Same result shape as LearnedCollisionModel (LearnedRisk, Window, Heat, LearnedModelState), so the arbiter, the gate,
// the border, the callouts, the heat map and the records work the same way (CollisionModelSwitch.swift picks one).
final class TwoFrameCollisionModel {
    static let bundledName = "zwager_horizons_fp16"
    static let frameWidth = 640, frameHeight = 360
    static let selfCheckTolerance = 0.05 // tests/edge/zwager_selfcheck/selfcheck.json "tolerance"
    static let traceLimit = 1500

    // Compute units. Default "auto": every unit this device offers is loaded once, checked on the golden windows and
    // timed; the fastest that passes the self-check is used and remembered (per iOS version and package). On later
    // starts only the remembered unit is loaded and checked again; if it fails, all are measured again.
    // Launch argument --twoframe-units cpu|gpu|all|ane (that unit only) or measure (measure all again).
    enum Units: String, CaseIterable {
        case cpu, gpu, all, ane
        var ml: MLComputeUnits { switch self { case .cpu: .cpuOnly; case .gpu: .cpuAndGPU; case .all: .all; case .ane: .cpuAndNeuralEngine } }
    }
    static let requestedUnits: String = {
        let a = ProcessInfo.processInfo.arguments
        return a.firstIndex(of: "--twoframe-units").flatMap { $0+1 < a.count ? a[$0+1] : nil } ?? "auto"
    }()
    static let measuredUnits: [Units] = {
        #if targetEnvironment(simulator)
        return [.cpu] // the Simulator runs Core ML on the Mac's CPU; GPU and Neural Engine numbers there mean nothing
        #else
        return [.cpu, .gpu, .all]
        #endif
    }()

    // Shared between the camera queue, the model queue and the main thread: guarded by `lock`.
    private let lock = NSLock()
    private var _state = LearnedModelState.off
    private var _latest: LearnedRisk?
    private var _heat: LearnedCollisionModel.Heat?
    private var heatSeq = 0
    private var _busy = false
    private var _error: String?
    private var _completed: [LearnedCollisionModel.Window] = []
    private var _latency = LatencyStats(), _maskMs = LatencyStats(), _frameMs = LatencyStats()
    private var _recentLatency: [Double] = []
    private var _firstResultWall: Double?
    private var _info: [String: Any] = [:]
    private var smoother = TwoFrameSmoother()
    private var generation = 0                    // results of an older generation (before a reset) are dropped
    private var trace: [[Double]] = []            // t, raw, smoothed, mask coverage, mask age, latency ms, boxes
    private var tracing = false
    private var started = false

    // Camera queue only.
    private var pairing = TwoFramePairing()
    private var enabled = true
    private var previousFrame: (buffer: CVPixelBuffer, t: Double)?
    private struct Pending { let t: Double; let previous: CVPixelBuffer; let current: CVPixelBuffer; let spacing: Double }
    private var pending: Pending?
    private var boxes: [TwoFrameMask.Box] = []
    private var boxesT: Double?
    private var boxesFrame = CGSize.zero
    private var lastFeedT: Double?
    private var runs = 0, skippedBusy = 0, skippedNoMask = 0, maskFresh = 0, maskRecent = 0, gridFrames = 0, restarts = 0
    private var framePool: CVPixelBufferPool?
    private let ciContext = CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull(), .cacheIntermediates: false])
    var synchronous = false                       // deterministic replay: wait for each prediction, never skip

    // Model queue only (after load).
    private let modelQueue = DispatchQueue(label: "distance.twoframefcw", qos: .userInitiated)
    private var model: MLModel?
    private let loaded = DispatchSemaphore(value: 0)
    private var startedWall = CACurrentMediaTime()

    init() {
        var p: CVPixelBufferPool?
        let attrs: [String: Any] = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                                    kCVPixelBufferWidthKey as String: Self.frameWidth, kCVPixelBufferHeightKey as String: Self.frameHeight,
                                    kCVPixelBufferIOSurfacePropertiesKey as String: [:]]
        CVPixelBufferPoolCreate(nil, [kCVPixelBufferPoolMinimumBufferCountKey as String: 4] as CFDictionary, attrs as CFDictionary, &p)
        framePool = p
    }

    var state: LearnedModelState { lock.lock(); defer { lock.unlock() }; return _state }
    var latest: LearnedRisk? { lock.lock(); defer { lock.unlock() }; return _latest }
    var latestHeat: LearnedCollisionModel.Heat? { lock.lock(); defer { lock.unlock() }; return _heat } // risk: this model's smoothed risk
    let hasHeatOutput = true // part of the contract (checked at load: a package without it fails to load)
    var lastLatencyMs: Double? { lock.lock(); defer { lock.unlock() }; return _latency.samples.last }
    var isStarted: Bool { lock.lock(); defer { lock.unlock() }; return started }

    // Loads, measures the compute units, self-checks and warms up on the model queue. Safe to call again (no effect).
    func start() {
        lock.lock()
        if started { lock.unlock(); return }
        started = true; _state = .loading
        lock.unlock()
        startedWall = CACurrentMediaTime()
        modelQueue.async { [self] in
            defer { loaded.signal() }
            do {
                guard let url = Bundle.main.url(forResource: Self.bundledName, withExtension: "mlmodelc") else {
                    throw Detector.error("\(Self.bundledName).mlpackage is not in the app")
                }
                let golden = try loadGolden()
                let weights = ((try? FileManager.default.attributesOfItem(atPath: url.appending(path: "weights/weight.bin").path))?[.size] as? Int) ?? 0
                let cacheKey = "twoFrame.units.\(ProcessInfo.processInfo.operatingSystemVersionString).\(weights)"
                var candidates: [Units]
                var why = "measured"
                if let forced = Units(rawValue: Self.requestedUnits) { candidates = [forced]; why = "launch argument" }
                else if Self.requestedUnits != "measure", let saved = UserDefaults.standard.string(forKey: cacheKey).flatMap(Units.init(rawValue:)),
                        Self.measuredUnits.contains(saved) { candidates = [saved]; why = "remembered from an earlier start" }
                else { candidates = Self.measuredUnits }
                var measured: [String: Any] = [:]
                var best: (units: Units, model: MLModel, ms: Double, check: [String: Any])?
                func measure(_ list: [Units]) {
                    for u in list {
                        do {
                            let r = try self.load(url, units: u, golden: golden)
                            measured[u.rawValue] = r.json
                            if r.ok, best == nil || r.ms < best!.ms { best = (u, r.model, r.ms, r.check) }
                        } catch { measured[u.rawValue] = ["error": error.localizedDescription, "ok": false] }
                    }
                }
                measure(candidates)
                if best == nil, why == "remembered from an earlier start" { // it no longer passes here: measure them all
                    why = "measured (the remembered unit failed)"
                    measure(Self.measuredUnits.filter { !candidates.contains($0) })
                }
                var info: [String: Any] = ["model": CollisionModelKind.twoFrame.rawValue, "file": url.lastPathComponent, "origin": "bundle",
                                           "unitsMeasured": measured, "unitsChoice": why, "selfCheckTolerance": Self.selfCheckTolerance,
                                           "input": "previous, current 640 x 360 BGRA; mask 256 x 144 gray", "output": "risk (raw), horizons [4], heat [1, 18, 32]",
                                           "heatOutput": true, "readyAfterMs": Int((CACurrentMediaTime()-startedWall)*1000)]
                guard let b = best else {
                    lock.lock(); _info = info; _state = .failed; _error = "self-check failed on every compute unit: \(measured)"; lock.unlock()
                    print("TWOFRAME_FCW self-check FAILED, not used \(info)")
                    return
                }
                if why.hasPrefix("measured") { UserDefaults.standard.set(b.units.rawValue, forKey: cacheKey) }
                model = b.model
                info["computeUnits"] = b.units.rawValue
                info["selfCheck"] = b.check
                info["loadLatencyMs"] = (b.ms*100).rounded()/100
                lock.lock()
                _info = info; _recentLatency = [b.ms]; _state = .ready
                lock.unlock()
                print("TWOFRAME_FCW ready \(info)")
            } catch {
                lock.lock(); _state = .failed; _error = error.localizedDescription; lock.unlock()
                print("TWOFRAME_FCW failed \(error.localizedDescription)")
            }
        }
    }

    // Not used at all (launch argument --learned-off): the rule is the FCW source.
    func disable() { lock.lock(); started = true; _state = .off; lock.unlock(); loaded.signal() }

    // Blocks until loading finished (deterministic replay starts only then). Returns the state.
    @discardableResult func waitUntilLoaded(timeout: Double = 180) -> LearnedModelState {
        if state == .loading { _ = loaded.wait(timeout: .now()+timeout); loaded.signal() }
        return state
    }

    func configure(_ c: LearnedFcwConfig) { enabled = c.enabled } // camera queue ("Dùng mô hình học")

    // Camera queue: a new source (replay start, seek, camera switch, model switch). Frames, boxes and smoothing start again.
    func reset() {
        pairing.reset(); previousFrame = nil; pending = nil; boxes = []; boxesT = nil; lastFeedT = nil
        lock.lock(); generation += 1; smoother.reset(); _latest = nil; _heat = nil; lock.unlock()
    }

    // Camera queue, every frame: `image` upright (as the detector sees it), `t` logic time.
    func feed(_ image: CIImage, t: Double) {
        // A decision still waiting here had no detection on its own frame: the newest boxes if recent enough, else skipped.
        resolvePending()
        lastFeedT = t
        let st = state
        guard st != .failed, st != .off, enabled else { return }
        let o = pairing.offer(t: t)
        if o.restarted {
            previousFrame = nil; restarts += 1
            lock.lock(); generation += 1; smoother.reset(); lock.unlock()
        }
        guard o.grid else { return }
        gridFrames += 1
        // 10 Hz when a prediction fits in 0.1 s, else a decision every 0.2 s. Deterministic replay waits: always 10 Hz.
        lock.lock()
        let recent = _recentLatency.isEmpty ? nil : _recentLatency.sorted()[_recentLatency.count/2]
        lock.unlock()
        pairing.stride = synchronous ? 1 : TwoFrameRate.stride(latencyMs: recent, current: pairing.stride)
        let f0 = CACurrentMediaTime()
        guard let buffer = render(image) else { previousFrame = nil; return }
        let frameMs = (CACurrentMediaTime()-f0)*1000
        lock.lock(); _frameMs.add(frameMs); lock.unlock()
        defer { previousFrame = (buffer, t) }
        guard o.decide, st == .ready, let prev = previousFrame else { return }
        pending = Pending(t: t, previous: prev.buffer, current: buffer, spacing: o.spacing)
    }

    // Camera queue, after the detector ran on the frame last given to `feed`: its boxes (pixels of that frame, origin
    // top-left). Cars, trucks, buses, motorbikes and bicycles make the mask.
    func noteDetections(_ detections: [Detection], frameSize: CGSize) {
        boxes = detections.filter { TwoFrameMask.vehicleClasses.contains($0.classID) }.map {
            TwoFrameMask.Box(x0: Double($0.box.minX), y0: Double($0.box.minY), x1: Double($0.box.maxX), y1: Double($0.box.maxY))
        }
        boxesT = lastFeedT; boxesFrame = frameSize
        resolvePending()
    }

    private func resolvePending() {
        guard let p = pending else { return }
        pending = nil
        let use = TwoFrameMaskUse.decide(frameT: p.t, boxesT: boxesT, gridInterval: pairing.gridInterval)
        guard use != .skip else { skippedNoMask += 1; return }
        if synchronous { modelQueue.sync {} } // replay: wait for the previous one instead of skipping
        lock.lock(); let busy = _busy; lock.unlock()
        if busy { skippedBusy += 1; return } // this decision is lost; the next grid frame tries again
        let m0 = CACurrentMediaTime()
        let cells = TwoFrameMask.rasterise(boxes, frameWidth: Double(boxesFrame.width), frameHeight: Double(boxesFrame.height))
        guard let mask = Self.maskBuffer(cells) else { return }
        let maskMs = (CACurrentMediaTime()-m0)*1000
        let coverage = TwoFrameMask.coverage(cells), age = p.t-(boxesT ?? p.t), count = boxes.count
        if use == .fresh { maskFresh += 1 } else { maskRecent += 1 }
        runs += 1
        lock.lock(); _busy = true; _maskMs.add(maskMs); let gen = generation; lock.unlock()
        let work = { [self] in
            var risk = Double.nan
            var heat: [Float]?
            let p0 = CACurrentMediaTime()
            if let model {
                do { let r = try Self.predict(model, previous: p.previous, current: p.current, mask: mask); risk = r.risk; heat = r.heat }
                catch { print("TWOFRAME_FCW prediction error \(error.localizedDescription)") }
            }
            let ms = (CACurrentMediaTime()-p0)*1000 // the model only (flow, both networks and the heat in one prediction)
            let mean = Self.meanRGB(p.current, every: 4)
            lock.lock()
            _busy = false
            _latency.add(ms)
            _recentLatency.append(ms); if _recentLatency.count > 15 { _recentLatency.removeFirst() }
            if gen == generation, risk.isFinite {
                let s = smoother.add(risk, t: p.t)
                _latest = LearnedRisk(risk: s, windowEnd: p.t)
                if _firstResultWall == nil { _firstResultWall = CACurrentMediaTime() }
                var w = LearnedCollisionModel.Window(end: p.t, risk: s, latencyMs: ms, assembleMs: maskMs, meanRGB: mean)
                if let heat {
                    heatSeq += 1
                    _heat = LearnedCollisionModel.Heat(grid: heat, risk: s, windowEnd: p.t, seq: heatSeq)
                    w.heatPeak = Heatmap.peak(heat, cols: Heatmap.cols)
                }
                _completed.append(w)
                if tracing, trace.count < Self.traceLimit { trace.append([p.t, risk, s, coverage, age, ms, Double(count)]) }
            }
            lock.unlock()
        }
        if synchronous { modelQueue.sync(execute: work) } else { modelQueue.async(execute: work) }
    }

    // MARK: loading, compute units, self-check

    private struct Golden { let name: String; let previous: CVPixelBuffer; let current: CVPixelBuffer; let mask: CVPixelBuffer
                            let expected: Double; let meanRGB: [Double]; let expectedMeanRGB: Any; let coverage: Double; let expectedCoverage: Any }

    // The golden windows (ios/TwoFrameSelfCheck, a copy of tests/edge/zwager_selfcheck): frames through the app's own
    // resize, masks as stored.
    private func loadGolden() throws -> [Golden] {
        guard let folder = Bundle.main.url(forResource: "TwoFrameSelfCheck", withExtension: nil),
              let data = try? Data(contentsOf: folder.appending(path: "selfcheck.json")),
              let meta = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let windows = meta["windows"] as? [[String: Any]], !windows.isEmpty else {
            throw Detector.error("two-frame self-check windows are not in the app") // never used unchecked
        }
        return try windows.map { w in
            guard let files = w["frames"] as? [String], files.count == 2, let maskFile = w["mask"] as? String, let expected = w["expected"] as? Double else {
                throw Detector.error("two-frame self-check: bad entry")
            }
            let frames = try files.map { f -> CVPixelBuffer in
                guard let img = CIImage(contentsOf: folder.appending(path: f), options: [.colorSpace: NSNull()]), let b = render(img) else {
                    throw Detector.error("two-frame self-check frame \(f) unreadable")
                }
                return b
            }
            guard let cells = Self.maskCells(folder.appending(path: maskFile)), let mask = Self.maskBuffer(cells) else {
                throw Detector.error("two-frame self-check mask \(maskFile) unreadable")
            }
            return Golden(name: w["name"] as? String ?? "", previous: frames[0], current: frames[1], mask: mask, expected: expected,
                          meanRGB: Self.meanRGB(frames[1], every: 1).map { ($0*100).rounded()/100 }, expectedMeanRGB: w["meanRGB"] ?? NSNull(),
                          coverage: (TwoFrameMask.coverage(cells)*10000).rounded()/10000, expectedCoverage: w["maskCoverage"] ?? NSNull())
        }
    }

    private struct Loaded { let model: MLModel; let ok: Bool; let ms: Double; let check: [String: Any]; let json: [String: Any] }

    // One compute unit: load, warm up, the golden windows (risk within the tolerance of the Mac's Core ML CPU result),
    // then the time of one prediction (median of 8). A model that answers differently on this chip is never used.
    private func load(_ url: URL, units: Units, golden: [Golden]) throws -> Loaded {
        let config = MLModelConfiguration()
        config.computeUnits = units.ml
        let t0 = CACurrentMediaTime()
        let m = try MLModel(contentsOf: url, configuration: config)
        let loadMs = (CACurrentMediaTime()-t0)*1000
        let d = m.modelDescription
        for (name, w, h) in [("previous", Self.frameWidth, Self.frameHeight), ("current", Self.frameWidth, Self.frameHeight), ("mask", TwoFrameMask.width, TwoFrameMask.height)] {
            guard let c = d.inputDescriptionsByName[name]?.imageConstraint, c.pixelsWide == w, c.pixelsHigh == h else {
                throw Detector.error("unexpected input `\(name)` of the two-frame model")
            }
        }
        guard d.outputDescriptionsByName["risk"] != nil, d.outputDescriptionsByName["heat"] != nil else { throw Detector.error("two-frame model without risk / heat outputs") }
        let g0 = golden[0]
        let t1 = CACurrentMediaTime()
        for _ in 0..<2 { _ = try Self.predict(m, previous: g0.previous, current: g0.current, mask: g0.mask) } // the first prediction plans the graph
        let warmMs = (CACurrentMediaTime()-t1)*1000
        var windows: [[String: Any]] = []
        var ok = true
        for g in golden {
            let r = try Self.predict(m, previous: g.previous, current: g.current, mask: g.mask)
            let pass = r.risk.isFinite && abs(r.risk-g.expected) <= Self.selfCheckTolerance && r.heat?.count == Heatmap.rows*Heatmap.cols
            ok = ok && pass
            let peak = r.heat.flatMap { Heatmap.peak($0, cols: Heatmap.cols) }
            windows.append(["name": g.name, "risk": (r.risk*10000).rounded()/10000, "expected": g.expected, "ok": pass,
                            "horizons": r.horizons.map { ($0*10000).rounded()/10000 }, "meanRGB": g.meanRGB, "expectedMeanRGB": g.expectedMeanRGB,
                            "maskCoverage": g.coverage, "expectedMaskCoverage": g.expectedCoverage,
                            "heatPeak": peak.map { ["row": $0.row, "col": $0.col, "value": Double(($0.value*1e4).rounded()/1e4)] as [String: Any] } ?? NSNull()])
        }
        var times: [Double] = []
        for _ in 0..<8 { let s = CACurrentMediaTime(); _ = try Self.predict(m, previous: g0.previous, current: g0.current, mask: g0.mask); times.append((CACurrentMediaTime()-s)*1000) }
        times.sort()
        let ms = times[times.count/2]
        let check: [String: Any] = ["windows": windows, "tolerance": Self.selfCheckTolerance]
        func r2(_ v: Double) -> Double { (v*100).rounded()/100 }
        return Loaded(model: m, ok: ok, ms: ms, check: check,
                      json: ["ok": ok, "loadMs": Int(loadMs), "warmupMs": Int(warmMs), "latencyMsP50": r2(ms), "latencyMsMin": r2(times[0]), "latencyMsMax": r2(times[times.count-1]),
                             "selfCheck": windows.map { ["name": $0["name"] ?? "", "risk": $0["risk"] ?? NSNull(), "expected": $0["expected"] ?? NSNull(), "ok": $0["ok"] ?? false] }])
    }

    // MARK: Core ML call

    private static func predict(_ m: MLModel, previous: CVPixelBuffer, current: CVPixelBuffer, mask: CVPixelBuffer) throws -> (risk: Double, horizons: [Double], heat: [Float]?) {
        let p = try MLDictionaryFeatureProvider(dictionary: ["previous": MLFeatureValue(pixelBuffer: previous), "current": MLFeatureValue(pixelBuffer: current),
                                                             "mask": MLFeatureValue(pixelBuffer: mask)])
        let out = try m.prediction(from: p)
        var risk = Double.nan
        if let r = out.featureValue(for: "risk")?.multiArrayValue, r.count > 0 { risk = r[0].doubleValue }
        let horizons = out.featureValue(for: "horizons")?.multiArrayValue.map { a in (0..<a.count).map { a[$0].doubleValue } } ?? []
        var heat: [Float]?
        if let h = out.featureValue(for: "heat")?.multiArrayValue, h.count == Heatmap.rows*Heatmap.cols {
            heat = (0..<h.count).map { max(0, h[$0].floatValue) } // [1, 18, 32] row-major: already the drawing grid
        }
        return (risk, horizons, heat)
    }

    // MARK: images

    // Upright frame -> 640 x 360 BGRA, the whole field of view squashed. An averaging downscale, never nearest:
    // the same size is copied; exactly half size (1280 x 720, the phone's default) is the 2 x 2 box mean (bilinear
    // sampling at the middle of four pixels), as the benchmark's cv2 INTER_AREA; any other size goes through the
    // Lanczos filter (prefiltered), as the video model's frames.
    private func render(_ image: CIImage) -> CVPixelBuffer? {
        let e = image.extent
        guard e.width > 0, e.height > 0, !e.isInfinite, let framePool else { return nil }
        var pb: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(nil, framePool, &pb) == kCVReturnSuccess, let pb else { return nil }
        let w = CGFloat(Self.frameWidth), h = CGFloat(Self.frameHeight)
        let moved = image.transformed(by: CGAffineTransform(translationX: -e.minX, y: -e.minY))
        let sx = w/e.width, sy = h/e.height
        let scaled: CIImage
        if abs(sx-1) < 1e-6, abs(sy-1) < 1e-6 { scaled = moved }
        else if (abs(sx-0.5) < 1e-6 && abs(sy-0.5) < 1e-6) || (sx > 1 && sy > 1) {
            scaled = moved.clampedToExtent().samplingLinear().transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        } else {
            let f = CIFilter(name: "CILanczosScaleTransform")!
            f.setValue(moved.clampedToExtent(), forKey: kCIInputImageKey) // edges clamped: the kernel does not darken the border
            f.setValue(sy, forKey: kCIInputScaleKey)
            f.setValue(sx/sy, forKey: kCIInputAspectRatioKey)
            guard let o = f.outputImage else { return nil }
            scaled = o
        }
        ciContext.render(scaled, to: pb, bounds: CGRect(x: 0, y: 0, width: w, height: h), colorSpace: nil)
        return pb
    }

    // 256 x 144 cells (0 / 255) -> a one-component pixel buffer.
    private static func maskBuffer(_ cells: [UInt8]) -> CVPixelBuffer? {
        guard cells.count == TwoFrameMask.width*TwoFrameMask.height else { return nil }
        var pb: CVPixelBuffer?
        guard CVPixelBufferCreate(nil, TwoFrameMask.width, TwoFrameMask.height, kCVPixelFormatType_OneComponent8,
                                  [kCVPixelBufferIOSurfacePropertiesKey as String: [:]] as CFDictionary, &pb) == kCVReturnSuccess, let pb else { return nil }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
        let rowBytes = CVPixelBufferGetBytesPerRow(pb)
        cells.withUnsafeBytes { src in
            for y in 0..<TwoFrameMask.height { memcpy(base+y*rowBytes, src.baseAddress!+y*TwoFrameMask.width, TwoFrameMask.width) }
        }
        return pb
    }

    // A stored mask (gray PNG, 256 x 144): > 127 is vehicle.
    private static func maskCells(_ url: URL) -> [UInt8]? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil), let img = CGImageSourceCreateImageAtIndex(src, 0, nil),
              img.width == TwoFrameMask.width, img.height == TwoFrameMask.height else { return nil }
        var px = [UInt8](repeating: 0, count: img.width*img.height)
        let ok = px.withUnsafeMutableBytes { raw -> Bool in
            guard let c = CGContext(data: raw.baseAddress, width: img.width, height: img.height, bitsPerComponent: 8, bytesPerRow: img.width,
                                    space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return false }
            c.interpolationQuality = .none
            c.draw(img, in: CGRect(x: 0, y: 0, width: img.width, height: img.height))
            return true
        }
        return ok ? px.map { $0 > 127 ? 255 : 0 } : nil
    }

    // Mean R, G, B (0..255) of a BGRA buffer, every `every`-th pixel in both directions (checks colour order and range).
    private static func meanRGB(_ pb: CVPixelBuffer, every: Int) -> [Double] {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return [0, 0, 0] }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), rowBytes = CVPixelBufferGetBytesPerRow(pb)
        var sum = [0, 0, 0], n = 0
        var y = 0
        while y < h {
            let row = base.advanced(by: y*rowBytes).assumingMemoryBound(to: UInt8.self)
            var x = 0
            while x < w { sum[0] += Int(row[x*4+2]); sum[1] += Int(row[x*4+1]); sum[2] += Int(row[x*4]); n += 1; x += every }
            y += every
        }
        return sum.map { n > 0 ? Double($0)/Double(n) : 0 }
    }

    // MARK: records

    // Decisions finished since the last call (camera queue, for the per-frame replay record). `risk` is the smoothed risk.
    func drainCompleted() -> [LearnedCollisionModel.Window] { lock.lock(); defer { lock.unlock() }; let w = _completed; _completed = []; return w }

    // Camera queue.
    var json: [String: Any] {
        lock.lock(); defer { lock.unlock() }
        var j = _info
        j["model"] = CollisionModelKind.twoFrame.rawValue
        j["state"] = _state.rawValue
        if let e = _error { j["error"] = e }
        j["windowsRun"] = runs               // the keys the video model uses (library result, engineer screen)
        j["windowsSkipped"] = skippedBusy
        j["decisions"] = ["run": runs, "skippedBusy": skippedBusy, "skippedNoMask": skippedNoMask, "maskFresh": maskFresh, "maskRecent": maskRecent,
                          "gridFrames": gridFrames, "restarts": restarts]
        j["latencyMs"] = _latency.json
        j["assembleMs"] = _maskMs.json       // the mask (rasterise + buffer)
        j["frameResizeMs"] = _frameMs.json
        j["frameStep"] = pairing.step
        j["frameIntervalS"] = pairing.frameInterval.map { ($0*1e5).rounded()/1e5 } ?? NSNull()
        j["pairSpacingS"] = (pairing.gridInterval*1e4).rounded()/1e4
        j["intervalS"] = (pairing.decisionInterval*1e4).rounded()/1e4
        j["decisionRate"] = pairing.stride <= 1 ? "10 Hz" : "5 Hz (a prediction does not fit in 0.1 s; the pair stays one step apart)"
        j["smoothing"] = "0.2, 0.3, 0.5 over the last three decisions"
        j["maskRule"] = "boxes of the same frame; else the newest boxes at most one grid step old; else the decision is skipped"
        j["synchronous"] = synchronous
        j["firstResultAfterStartMs"] = _firstResultWall.map { Int(($0-startedWall)*1000) } ?? NSNull()
        if tracing {
            j["trace"] = ["columns": ["t", "raw", "smoothed", "maskCoverage", "maskAgeS", "latencyMs", "boxes"], "truncated": trace.count >= Self.traceLimit,
                          "rows": trace.map { r in [(r[0]*1e4).rounded()/1e4, (r[1]*1e4).rounded()/1e4, (r[2]*1e4).rounded()/1e4, (r[3]*1e4).rounded()/1e4,
                                                    (r[4]*1e4).rounded()/1e4, (r[5]*100).rounded()/100, r[6]] }] as [String: Any]
        }
        return j
    }

    // A fresh run (replay start): counters, latencies and the decision trace start again; the loaded model is kept.
    // The trace (every decision: raw and smoothed risk, mask) is kept for replays only, at most `traceLimit` decisions.
    func resetStats(trace on: Bool = true) {
        lock.lock()
        _latency = LatencyStats(); _maskMs = LatencyStats(); _frameMs = LatencyStats(); _completed = []; _firstResultWall = nil
        trace = []; tracing = on
        lock.unlock()
        startedWall = CACurrentMediaTime()
        runs = 0; skippedBusy = 0; skippedNoMask = 0; maskFresh = 0; maskRecent = 0; gridFrames = 0; restarts = 0
    }
}
