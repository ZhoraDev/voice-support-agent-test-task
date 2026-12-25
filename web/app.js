const { ParticipantKind, Room, RoomEvent, Track } = LivekitClient;

const AGENT_TIMEOUT_MS = 15_000;
const AGENT_STATES = {
  listening: "Listening",
  thinking: "Thinking…",
  speaking: "Speaking. You can interrupt.",
};

const messages = document.querySelector("#messages");
const status = document.querySelector("#status");
const talk = document.querySelector("#talk");
const composer = document.querySelector("#composer");
const text = document.querySelector("#text");

let connection = null;

function showMessage(speaker) {
  const item = document.createElement("li");
  item.className = speaker;
  messages.append(item);
  return (content) => {
    item.textContent = content;
    item.scrollIntoView({ block: "end" });
  };
}

/** Browsers allow sound only after a click or a key press, so the call starts with the first one. */
function connect() {
  connection ??= openRoom().catch((error) => {
    connection = null;
    throw error;
  });
  return connection;
}

async function openRoom() {
  status.textContent = "Connecting…";
  const response = await fetch("/token", { method: "POST" });
  if (!response.ok) throw new Error(`no access token (HTTP ${response.status})`);
  const { url, token } = await response.json();

  const room = new Room();
  const agentJoined = waitForAgent(room);
  room.registerTextStreamHandler("lk.transcription", (reader, participant) =>
    showTranscript(reader, participant.identity === room.localParticipant.identity),
  );
  room.on(RoomEvent.TrackSubscribed, (track) => {
    if (track.kind === Track.Kind.Audio) document.body.append(track.attach());
  });
  room.on(RoomEvent.ParticipantAttributesChanged, (changed) => {
    const state = AGENT_STATES[changed["lk.agent.state"]];
    if (state) status.textContent = state;
  });
  room.on(RoomEvent.ParticipantDisconnected, (participant) => {
    if (participant.kind === ParticipantKind.AGENT) room.disconnect();
  });
  room.on(RoomEvent.Disconnected, () => {
    connection = null;
    setTalking(false);
    status.textContent = "The call ended. Press Talk or type to start a new one.";
  });

  await room.connect(url, token);
  await room.startAudio();
  try {
    await agentJoined;
  } catch (error) {
    await room.disconnect();
    throw error;
  }
  return room;
}

function waitForAgent(room) {
  return new Promise((resolve, reject) => {
    const check = () => {
      const participants = [...room.remoteParticipants.values()];
      if (participants.some((participant) => participant.kind === ParticipantKind.AGENT)) {
        clearTimeout(timer);
        resolve();
      }
    };
    const timer = setTimeout(
      () => reject(new Error("the agent did not join. Is it running?")),
      AGENT_TIMEOUT_MS,
    );
    room.on(RoomEvent.ParticipantConnected, check);
    room.on(RoomEvent.Connected, check);
  });
}

const segments = new Map();

async function showTranscript(reader, isUser) {
  const id = reader.info.attributes["lk.segment_id"] ?? reader.info.id;
  if (!segments.has(id)) segments.set(id, showMessage(isUser ? "user" : "agent"));
  let content = "";
  for await (const chunk of reader) {
    content += chunk;
    segments.get(id)(content);
  }
}

function setTalking(on) {
  talk.setAttribute("aria-pressed", String(on));
  talk.textContent = on ? "Mute" : "Talk";
}

async function run(action) {
  talk.disabled = true;
  try {
    await action();
  } catch (error) {
    status.textContent =
      error.name === "NotAllowedError"
        ? "The browser blocked the microphone. Allow it for this page, or type instead."
        : `Something went wrong: ${error.message}`;
  } finally {
    talk.disabled = false;
  }
}

talk.addEventListener("click", () =>
  run(async () => {
    const room = await connect();
    const on = !room.localParticipant.isMicrophoneEnabled;
    await room.localParticipant.setMicrophoneEnabled(on);
    setTalking(on);
  }),
);

composer.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = text.value.trim();
  if (!question) return;
  text.value = "";
  run(async () => {
    const room = await connect();
    showMessage("user")(question);
    await room.localParticipant.sendText(question, { topic: "lk.chat" });
  });
});
