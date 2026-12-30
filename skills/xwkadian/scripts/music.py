"""Propose and audit visual edit points from a selected local track, at 30 fps."""
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess as sp
import cv2
import numpy as np


def peaks(path):
    raw = sp.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                           "-map", "0:a:0", "-ac", "1", "-ar", "24000", "-f", "f32le", "-"])
    signal = np.frombuffer(raw, "<f4")
    if len(signal) < 24000 or np.max(np.abs(signal)) < .001:
        raise ValueError("音轨过短或接近静音，请核对选段和音源")
    frames = round(len(signal) / 800)
    w = np.hanning(960)
    blocks = np.lib.stride_tricks.sliding_window_view(np.pad(signal, (480,480)),960)[::120]
    flux = []
    for i in range(0,len(blocks)-1,2048):
        spec = np.log1p(np.abs(np.fft.rfft(blocks[i:i+2049]*w,axis=1))[:,2:321])
        flux.append(np.maximum(np.diff(spec,axis=0),0).mean(1))
    y = np.concatenate(flux)
    y /= max(float(np.percentile(y,99.5)),1e-7)
    top = np.flatnonzero((y[1:-1]>y[:-2]) & (y[1:-1]>=y[2:]))+1
    candidates = [((int(i)+.5)*.15,float(y[i])) for i in top if y[i] >= .14]
    return frames, candidates


def shot_limit(marks):
    """Earliest valid cuts maximize capacity. A scene consumes dark, A, B, full."""
    if (len(marks)<5 or marks[0]!=0 or any(type(x)!=int for x in marks)
            or any(b-a<2 for a,b in zip(marks,marks[1:])) or marks[-1]-marks[-2]<6):
        raise ValueError("拍表需从 0 开始、间隔至少两帧，末次全亮至少六帧")
    left = count = 0
    for right in range(4,len(marks)):
        if (right-left>=4 and marks[right]-marks[left]>=27 and marks[right]-marks[right-1]>=6
                and (left or marks[right]-marks[1]>=12)):
            count+=1
            left=right
    return count


def save_report(out,start,total,mode,limit,extra):
    doc={"mode":mode,"start_sec":start,"body_frames":total,"fps":30,"max_shots":limit,
         "audio_sha256":hashlib.sha256((out/"music.m4a").read_bytes()).hexdigest(),**extra}
    (out/"analysis.json").write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding="utf8")
    print(f"{mode} | {total} 帧 | 按当前拍表最多 {limit} 镜。先确认节奏与可读性，再选片。")


def load_score(out):
    info=json.loads((out/"analysis.json").read_text(encoding="utf8"))
    if info["mode"]=="silent-preview":return None,12
    if hashlib.sha256((out/"music.m4a").read_bytes()).hexdigest()!=info["audio_sha256"]:
        raise ValueError("音乐发生变化，请重新分析")
    if info["mode"]=="cedar-shed":
        return None,12
    marks=json.loads((out/"marks.json").read_text(encoding="utf-8-sig"))
    if not marks or marks[-1]!=info["body_frames"]:
        raise ValueError("拍表终点不等于用户选段帧数")
    limit=shot_limit(marks)
    if limit<1:raise ValueError("可用拍点不足，请重新取段")
    return marks,limit


def analyze(media, out, start=0, duration=None,force_custom=False):
    if not media.is_file() or not math.isfinite(start) or start < 0:
        raise ValueError("需要本地文件和有效起点")
    if duration is not None and (not math.isfinite(duration) or duration < 1):
        raise ValueError("选段时长至少一秒")
    if out.exists() and any(out.iterdir()):
        raise ValueError("选段请用空输出目录")
    out.mkdir(parents=True,exist_ok=True)
    track = out/"music.m4a"
    # Retain the source. This cut becomes the shared clock for analysis and muxing.
    from audio_source import streams,check_track
    from beatcheck import attacks
    audio=next((s for s in streams(media) if s["codec_type"]=="audio"),None)
    if not audio:raise ValueError("没有可用音轨，请指定配乐文件")
    length=float(audio.get("duration") or 0)
    search = not force_custom and abs(float(duration or (length-start))-14.2)<=.045
    if search and start==0 and duration is None and audio["codec_name"]=="aac":
        sp.run(["ffmpeg","-nostdin","-v","error","-i",str(media),"-map","0:a:0",
                "-map_metadata","-1","-map_chapters","-1","-c:a","copy",str(track)],check=True)
    args = ["-t",str(duration)] if duration is not None else []
    if not track.exists():sp.run(["ffmpeg","-nostdin","-v","error","-ss",str(start),"-i",str(media),
            "-map","0:a:0","-map_metadata","-1","-map_chapters","-1",*args,
            "-af","asetpts=PTS-STARTPTS","-c:a","aac","-ar","48000","-b:a","192k",str(track)],check=True)
    if search:
        try:
            _,exact=check_track(track,allow_aligned=True)
            measured=attacks(track,strict=not exact)
        except (KeyError,ValueError):
            print("该片段不能直接套用预置拍表，转为独立分析。")
        else:
            save_report(out,start,426,"cedar-shed",12,{"exact":exact,"measured":measured})
            return
    _, candidates = peaks(track)
    total = round(30*float(sp.check_output(["ffprobe","-v","error","-select_streams","a:0",
        "-show_entries","stream=duration","-of","csv=p=0",str(track)])))
    if not candidates:
        raise ValueError("未检测到可用的起音，另选片段或人工听辨")
    floor = max(.32, float(np.percentile([v for _,v in candidates],65)))
    anchors = set()
    for pos,strength in sorted(candidates,key=lambda item:-item[1]):
        at = round(pos)
        if strength>=floor and 2<=at<=total-6 and anchors.isdisjoint(range(at-2,at+3)):
            anchors.add(at)
    with (out/"onsets.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["秒","实测帧","相对强度","候选切点"])
        for pos,value in candidates:
            writer.writerow([round(pos/30,4),round(pos,3),round(value,4),round(pos) in anchors])
    marks=[0,*sorted(anchors),total]
    (out/"marks.json").write_text(json.dumps(marks),encoding="utf8")
    print(f"选段起点 {start:.3f}s，共 {total} 帧，{len(anchors)} 个候选。先复听并修订 marks.json，再按可读性取舍镜头。")
    if len(anchors)>=3:
        limit=shot_limit(marks)
        top=[round(t,3) for t,s in candidates if round(t) in anchors and s>=max(floor,.8)]
        runs=[[a,b] for a,b in zip(marks[1:-2],marks[2:-1]) if b-a<=5]
        gaps=[[a,b] for a,b in zip(marks,marks[1:]) if b-a>=24]
        save_report(out,start,total,"custom",limit,{"accent_frames":top,"fast_pairs":runs,
            "gaps":gaps,"first":marks[1],"last":marks[-2],"candidate_count":len(anchors)})
        if not limit:raise ValueError("当前选段太短，请重新取段")
    if len(anchors)<3:
        raise ValueError("可用起音太少，请复听或另选节奏更清楚的一段")


def audit(doc, path, report):
    from audio_source import streams
    from beatcheck import short
    if report.exists():
        raise FileExistsError(report)
    tracks=streams(path)
    video=next(s for s in tracks if s["codec_type"]=="video")
    audio=next((s for s in tracks if s["codec_type"]=="audio"),None)
    if not audio or video["avg_frame_rate"]!="30/1" or abs(float(audio["start_time"])-float(video["start_time"]))>1/60:
        raise ValueError("音画起点或帧率不符，请先修正封装")
    _, points=peaks(path)
    events={a:(i,s,tag,parts) for i,s in enumerate(doc["scenes"],1)
            for a,b,tag,parts in s["events"] if a}
    cap=cv2.VideoCapture(str(path))
    report.parent.mkdir(exist_ok=True,parents=True)
    failed=[]
    try:
        with report.open("x",encoding="utf8",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(["镜头","画面帧","实测起音帧","帧差","动作","变化面积%","变化强度","检查"])
            prev=None
            for frame in range(max(events)+1):
                ok,image=cap.read()
                if not ok:raise ValueError("视频解码中断")
                if frame in events or frame+1 in events:
                    h,w=image.shape[:2]
                    z=360/max(w,h)
                    thumb=cv2.resize(image,(round(w*z),round(h*z)),interpolation=cv2.INTER_AREA)
                    if frame in events:
                        i,scene,tag,parts=events[frame]
                        delta=cv2.absdiff(thumb,prev).max(2)
                        area=100*float((delta>=24).mean())
                        power=float(np.where(delta>=24,delta,0).mean())
                        near=[p for p in points if abs(p[0]-frame)<=1.1]
                        actual=max(near,key=lambda p:p[1])[0] if near else None
                        reason="通过"
                        if area<(1.15 if short(scene) else .52) or power<.42:
                            reason="画面变化弱"
                        elif actual is None:
                            reason="切暗准备" if parts=="dark" else "未检出对应起音"
                        if reason not in ("通过","切暗准备"):failed.append((frame,reason))
                        writer.writerow([i,frame,round(actual,3) if near else "",round(frame-actual,3) if near else "",
                                         tag,round(area,3),round(power,3),reason])
                    prev=thumb
    finally:
        cap.release()
    if failed:
        raise ValueError(f"复核 sync.csv 中的 {len(failed)} 个切点，检查选段、蒙版和起音。{failed[:5]}")
    print(f"已核对用户配乐的 {len(events)} 个画面切点，另须复听重音、连击、漏拍与收尾。")
