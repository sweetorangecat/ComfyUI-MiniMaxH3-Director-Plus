// inspect_reference_video.swift
//
// macOS 原生 AVFoundation 参考视频勘验器：无需 ffmpeg / cv2。
// 输出：元数据、等间隔抽帧（PNG）、可选音轨导出（m4a）。
//
// Usage:
//   swift tools/inspect_reference_video.swift <video.mp4> <outdir> <frameCount> [audio.m4a]
//
// 注意：帧文件名统一 %03d 补零。曾经用 %02d 导致超过 100 帧后字典序错乱
// （f100 排在 f11 前），切镜检测因此得出负时长，务必保持三位补零。
//
// 抽帧后可用 tools/detect_shots.py 做切镜检测；若视频是手机录屏，需先用
// detect_shots.py 的 --crop 剥掉状态栏 / 播放器 UI 与左右黑边。

import Foundation
import AVFoundation
import AppKit

let args = CommandLine.arguments
guard args.count >= 4 else {
    print("usage: inspect_reference_video.swift <video> <outdir> <frameCount> [audio.m4a]")
    exit(1)
}
let path = args[1]
let outdir = args[2]
let count = Int(args[3]) ?? 16
let audioOut = args.count >= 5 ? args[4] : nil

try? FileManager.default.createDirectory(atPath: outdir, withIntermediateDirectories: true)
let url = URL(fileURLWithPath: path)
let asset = AVURLAsset(url: url)

let dur = asset.duration.seconds
let vts = asset.tracks(withMediaType: .video)
let ats = asset.tracks(withMediaType: .audio)
print(String(format: "DURATION=%.3f", dur))
print("VIDEO_TRACKS=\(vts.count) AUDIO_TRACKS=\(ats.count)")
if let vt = vts.first {
    let sz = vt.naturalSize
    print(String(format: "SIZE=%.0fx%.0f FPS=%.3f", sz.width, sz.height, vt.nominalFrameRate))
}

// ---- 等间隔抽帧 ----
let gen = AVAssetImageGenerator(asset: asset)
gen.appliesPreferredTrackTransform = true
gen.requestedTimeToleranceBefore = CMTime(seconds: 0.05, preferredTimescale: 600)
gen.requestedTimeToleranceAfter = CMTime(seconds: 0.05, preferredTimescale: 600)

let step = dur / Double(count)
for i in 0..<count {
    let t = step * (Double(i) + 0.5)
    let cm = CMTime(seconds: t, preferredTimescale: 600)
    do {
        let cg = try gen.copyCGImage(at: cm, actualTime: nil)
        let rep = NSBitmapImageRep(cgImage: cg)
        if let data = rep.representation(using: .png, properties: [:]) {
            let fname = String(format: "f%03d_%.2fs.png", i, t)
            let out = (outdir as NSString).appendingPathComponent(fname)
            try data.write(to: URL(fileURLWithPath: out))
            print(String(format: "FRAME %03d t=%.2f px=%dx%d -> %@", i, t, cg.width, cg.height, fname))
        }
    } catch {
        print("ERR frame \(i) at \(t): \(error)")
    }
}

// ---- 可选：导出音轨（供 ASR 认歌 / 认台词）----
if let audioOut = audioOut {
    let dst = URL(fileURLWithPath: audioOut)
    let sem = DispatchSemaphore(value: 0)
    if let exp = AVAssetExportSession(asset: asset, presetName: AVAssetExportPresetAppleM4A) {
        try? FileManager.default.removeItem(at: dst)
        exp.outputURL = dst
        exp.outputFileType = .m4a
        exp.timeRange = CMTimeRange(start: .zero, duration: asset.duration)
        exp.exportAsynchronously {
            print("AUDIO_STATUS=\(exp.status.rawValue) ERR=\(String(describing: exp.error))")
            sem.signal()
        }
        _ = sem.wait(timeout: .now() + 180)
    } else {
        print("NO_EXPORT_SESSION")
    }
}
