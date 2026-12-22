/**
 * camera.js — Browser webcam lifecycle via navigator.mediaDevices.getUserMedia.
 *
 * Keeping camera setup in its own module makes it easy to start, stop, and
 * turn cryptic browser permission errors into clear guidance for the user.
 */

/**
 * Request webcam access and attach the live MediaStream to the given <video> element.
 *
 * @param {HTMLVideoElement} videoEl
 * @returns {Promise<MediaStream>}
 */
export async function startWebcam(videoEl) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw createFriendlyCameraError("NotSupportedError");
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        // Prefer front-facing camera with crisp 720p proportions for sign clarity
        facingMode: "user",
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
    });

    videoEl.srcObject = stream;

    // Wait until the browser knows the video's true width/height before starting inference
    await new Promise((resolve, reject) => {
      const onLoaded = () => {
        cleanup();
        resolve();
      };
      const onError = (err) => {
        cleanup();
        reject(err);
      };
      const cleanup = () => {
        videoEl.removeEventListener("loadedmetadata", onLoaded);
        videoEl.removeEventListener("error", onError);
      };

      if (videoEl.readyState >= HTMLMediaElement.HAVE_METADATA) {
        resolve();
        return;
      }

      videoEl.addEventListener("loadedmetadata", onLoaded);
      videoEl.addEventListener("error", onError);
    });

    await videoEl.play();
    return stream;
  } catch (error) {
    throw createFriendlyCameraError(error?.name, error?.message);
  }
}

/**
 * Stop every active camera track so the webcam indicator LED turns off cleanly.
 *
 * @param {MediaStream | null} stream
 * @param {HTMLVideoElement} videoEl
 */
export function stopWebcam(stream, videoEl) {
  if (stream) {
    for (const track of stream.getTracks()) {
      track.stop();
    }
  }
  if (videoEl) {
    videoEl.pause();
    videoEl.srcObject = null;
  }
}

/**
 * Convert DOMException error names into helpful, plain-English UI messages.
 *
 * @param {string} errorName
 * @param {string} [fallbackMessage]
 * @returns {{ title: string, message: string, code: string }}
 */
function createFriendlyCameraError(errorName, fallbackMessage) {
  switch (errorName) {
    case "NotAllowedError":
    case "PermissionDeniedError":
      return {
        code: errorName,
        title: "Camera Permission Denied",
        message:
          "Your browser blocked webcam access. Allow camera permission in the address bar, then click Retry Camera.",
      };
    case "NotFoundError":
    case "DevicesNotFoundError":
      return {
        code: errorName,
        title: "No Camera Found",
        message:
          "We couldn't find a connected webcam. Plug in or enable a camera, then click Retry Camera.",
      };
    case "NotReadableError":
    case "TrackStartError":
      return {
        code: errorName,
        title: "Camera Already in Use",
        message:
          "Another app (like Zoom, Meet, or FaceTime) may be using your webcam. Close it and click Retry Camera.",
      };
    case "NotSupportedError":
      return {
        code: errorName,
        title: "Webcam API Unavailable",
        message:
          "This browser or page context doesn't support getUserMedia. Open the app on localhost or HTTPS in a modern browser.",
      };
    default:
      return {
        code: errorName || "CameraError",
        title: "Unable to Start Camera",
        message:
          fallbackMessage ||
          "Something went wrong while opening your webcam. Check your camera settings and click Retry Camera.",
      };
  }
}
