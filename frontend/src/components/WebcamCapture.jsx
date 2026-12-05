import React, { useEffect, useRef, useState } from "react";

export default function WebcamCapture({ onCapture, onError }) {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const [active, setActive] = useState(false);
  const [starting, setStarting] = useState(false);
  const mounted = useRef(false);

  const start = async () => {
    setStarting(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      if (!mounted.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      streamRef.current = stream;
      setActive(true);
    } catch (err) {
      if (mounted.current) onError("Could not access the webcam. Check browser permissions.");
    } finally {
      if (mounted.current) setStarting(false);
    }
  };

  const stop = () => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    setActive(false);
  };

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      streamRef.current?.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (active && videoRef.current) videoRef.current.srcObject = streamRef.current;
  }, [active]);

  const capture = () => {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    canvas.toBlob((blob) => {
      if (!blob) return;
      const file = new File([blob], "webcam-capture.jpg", { type: "image/jpeg" });
      onCapture(file);
    }, "image/jpeg", 0.92);
  };

  return (
    <div>
      {!active ? (
        <button onClick={start} disabled={starting}>🎥 Start webcam</button>
      ) : (
        <>
          <video ref={videoRef} className="webcam-preview" autoPlay playsInline muted />
          <div className="controls" style={{ marginTop: 10 }}>
            <button className="primary" onClick={capture}>📸 Capture & analyze</button>
            <button onClick={stop}>Stop webcam</button>
          </div>
        </>
      )}
    </div>
  );
}
