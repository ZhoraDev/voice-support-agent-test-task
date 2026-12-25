import { drawWave } from "/static/wave.js";

const { ParticipantKind, Room, RoomEvent, Track, createAudioAnalyser } = LivekitClient;

const AGENT_TIMEOUT_MS = 15_000;

const find = (selector) => document.querySelector(selector);
const messages = find("#messages");
const talk = find("#talk");
const text = find("#text");

/** Everything that belongs to one call; null between calls. */
let call = null;

// What the page shows

function render(idleStatus = "") {
  const micOn = call?.room.localParticipant.isMicrophoneEnabled ?? false;
  const agentSpeaks = call?.agentState === "speaking";
  document.body.dataset.call = !call ? "idle" : call.live ? "live" : "connecting";
  document.body.dataset.speaker = agentSpeaks ? "agent" : micOn ? "you" : "";
  find("#status").textContent = call ? describe(micOn) : idleStatus;
  talk.setAttribute("aria-pressed", String(micOn));
  talk.querySelector("span").textContent = micOn
    ? "Mute"
    : call?.live
      ? "Turn on microphone"
      : "Start talking";
  talk.querySelector("use").setAttribute("href", micOn ? "#mic-off" : "#mic");
}

function describe(micOn) {
  if (!call.live) return "Connecting…";
  if (call.agentState === "thinking") return "Thinking…";
  if (call.agentState === "speaking") return micOn ? "Speaking, talk to interrupt" : "Speaking";
  return micOn ? "Listening" : "Microphone is off";
}

function showError(message = "") {
  find("#error").textContent = message;
  find("#error").hidden = !message;
}

/** Add a line to the conversation and return a function that sets its text. */
function addLine(kind) {
  const line = document.createElement("li");
  line.className = kind;
  return (content) => {
    const distance = messages.scrollHeight - messages.scrollTop - messages.clientHeight;
    const isNew = !line.isConnected;
    if (isNew) messages.append(line);
    line.textContent = content;
    // Someone who scrolled up to read is left there, unless they have just said something.
    if (distance < 80 || (isNew && kind === "user")) messages.scrollTop = messages.scrollHeight;
  };
}

/** Between calls both voices idle together; during a call the line follows whoever speaks. */
function voices() {
  if (!call) return ["--agent", "--you"].map((color) => ({ color, level: 0.7 }));
  const { speaker } = document.body.dataset;
  const volume = call.meters[speaker]?.calculateVolume() ?? 0;
  return [{ color: speaker ? `--${speaker}` : "--rule", level: Math.min(1, volume * 2) }];
}

// The call

/** Browsers allow sound only after a click or a key press, so the call starts with the first one. */
function connect() {
  if (!call) {
    call = { room: new Room(), live: false, agentState: "", meters: {}, lines: new Map() };
    call.ready = open(call);
  }
  return call.ready;
}

async function open(current) {
  const { room } = current;
  if (messages.childElementCount) addLine("new-call")("New call");
  render();

  const agentJoined = waitForAgent(room);
  room.registerTextStreamHandler("lk.transcription", (reader, participant) =>
    showTranscript(current, reader, participant.identity === room.localParticipant.identity),
  );
  room.on(RoomEvent.TrackSubscribed, (track) => {
    if (track.kind !== Track.Kind.Audio) return;
    document.body.append(track.attach());
    current.meters.agent = createAudioAnalyser(track);
  });
  room.on(RoomEvent.ParticipantAttributesChanged, (changed) => {
    current.agentState = changed["lk.agent.state"] ?? current.agentState;
    render();
  });
  room.on(RoomEvent.ParticipantDisconnected, (participant) => {
    if (participant.kind === ParticipantKind.AGENT) room.disconnect();
  });
  room.on(RoomEvent.Disconnected, () => close(current, "Call ended"));

  try {
    const response = await fetch("/token", { method: "POST" });
    if (!response.ok) throw new Error(`no access token (HTTP ${response.status})`);
    const { url, token } = await response.json();
    if (call !== current) throw new Error("the call was ended");
    await room.connect(url, token);
    await room.startAudio();
    await agentJoined;
  } catch (error) {
    close(current);
    await room.disconnect();
    throw error;
  }
  current.live = true;
  render();
  return room;
}

function close(finished, status) {
  if (call !== finished) return;
  call = null;
  for (const meter of Object.values(finished.meters)) meter.cleanup();
  for (const sound of document.querySelectorAll("audio")) sound.remove();
  render(status);
}

function waitForAgent(room) {
  const joined = new Promise((resolve, reject) => {
    const timer = setTimeout(
      () => reject(new Error("the agent did not join. Is it running?")),
      AGENT_TIMEOUT_MS,
    );
    const check = () => {
      const participants = [...room.remoteParticipants.values()];
      if (participants.some((participant) => participant.kind === ParticipantKind.AGENT)) {
        clearTimeout(timer);
        resolve();
      }
    };
    room.on(RoomEvent.ParticipantConnected, check);
    room.on(RoomEvent.Connected, check);
    room.on(RoomEvent.Disconnected, () => {
      clearTimeout(timer);
      reject(new Error("the call was cut off"));
    });
  });
  // It may fail before anyone waits for it, when the connection itself fails.
  joined.catch(() => {});
  return joined;
}

async function showTranscript({ lines }, reader, isUser) {
  const id = reader.info.attributes["lk.segment_id"] ?? reader.info.id;
  if (!lines.has(id)) lines.set(id, addLine(isUser ? "user" : "agent"));
  let content = "";
  for await (const chunk of reader) {
    content += chunk;
    lines.get(id)(content);
  }
}

// What the user does

async function run(action) {
  showError();
  talk.disabled = true;
  let started = call;
  try {
    const connected = connect();
    started = call;
    await action(await connected);
  } catch (error) {
    if (started?.endedByUser) return;
    showError(
      error.name === "NotAllowedError"
        ? "The browser blocked the microphone. Allow it for this page, or type your question."
        : `The call failed: ${error.message}`,
    );
  } finally {
    talk.disabled = false;
    render(find("#status").textContent);
  }
}

async function toggleMicrophone(room) {
  const { localParticipant } = room;
  await localParticipant.setMicrophoneEnabled(!localParticipant.isMicrophoneEnabled);
  const { track } = localParticipant.getTrackPublication(Track.Source.Microphone) ?? {};
  if (track && call) call.meters.you ??= createAudioAnalyser(track, { cloneTrack: true });
}

function ask(question) {
  run(async (room) => {
    addLine("user")(question);
    await room.localParticipant.sendText(question, { topic: "lk.chat" });
  });
}

talk.addEventListener("click", () => run(toggleMicrophone));

find("#end").addEventListener("click", () => {
  call.endedByUser = true;
  call.room.disconnect();
  close(call, "Call ended");
});

find("#welcome").addEventListener("click", ({ target }) => {
  if (target.matches("button")) ask(target.textContent);
});

find("#composer").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = text.value.trim();
  if (!question) return;
  text.value = "";
  ask(question);
});

drawWave(find("#wave"), voices);
