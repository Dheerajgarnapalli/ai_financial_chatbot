async function sendMessage() {
  const input = document.getElementById("userInput");
  const message = input.value.trim();
  if (!message) return;
  const res = await fetch("http://127.0.0.1:5000/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message }),
  });
  const data = await res.json();
  document.getElementById("chatbox").innerHTML += `<p><b>You:</b> ${message}</p>`;
  document.getElementById("chatbox").innerHTML += `<p><b>Bot:</b> ${data.reply}</p>`;
  input.value = "";
}
