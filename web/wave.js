/**
 * Draws the voice line. `getVoices` returns the voices to show, each with a CSS color variable and
 * a level from 0 to 1: a silent voice is a flat line.
 */
export function drawWave(canvas, getVoices) {
  const context = canvas.getContext("2d");
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const shown = new Map();

  function frame(time) {
    const { clientWidth: width, clientHeight: height } = canvas;
    canvas.width = Math.round(width * devicePixelRatio);
    canvas.height = Math.round(height * devicePixelRatio);
    context.scale(devicePixelRatio, devicePixelRatio);
    context.lineWidth = 3;
    context.lineCap = "round";

    const styles = getComputedStyle(canvas);
    getVoices().forEach(({ color, level }, index) => {
      const smooth = (shown.get(color) ?? 0) + (level - (shown.get(color) ?? 0)) * 0.18;
      shown.set(color, smooth);
      const moment = reducedMotion.matches ? 0 : time;
      context.strokeStyle = styles.getPropertyValue(color);
      context.beginPath();
      for (let x = 2; x <= width - 2; x += 3) {
        const position = x / width;
        const fade = Math.sin(Math.PI * position) ** 2;
        const ripple =
          Math.sin(position * 24 - moment / 190 + index * 2.4) * 0.6 +
          Math.sin(position * 41 + moment / 130 + index) * 0.4;
        context.lineTo(x, height / 2 + ripple * fade * smooth * height * 0.46);
      }
      context.stroke();
    });
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}
