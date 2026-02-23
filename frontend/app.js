// --- CONFIGURATION ---
// In production, change this to your deployed Render or backend URL
const API_URL = "http://127.0.0.1:8000/chat";

// Generate a unique session ID for this browser tab to maintain chat history
const sessionId = crypto.randomUUID();

// --- DOM ELEMENTS ---
const chatContainer = document.getElementById("chat-container");
const chatInput = document.getElementById("chat-input");
const sendBtn = document.getElementById("send-btn");
const diagnosticLog = document.getElementById("diagnostic-log");

// --- UI HELPERS ---
function addLog(message, type = "info") {
    const time = new Date().toISOString().substring(11, 23); // HH:MM:SS.mmm
    let colorClass = "text-slate-400"; // default
    
    if (type === "success") colorClass = "text-emerald-500";
    if (type === "warning") colorClass = "text-fuchsia-400";
    if (type === "error") colorClass = "text-red-500";
    if (type === "system") colorClass = "text-blue-400";

    const logEntry = document.createElement("div");
    logEntry.innerHTML = `<span class="text-slate-600">[${time}]</span> <span class="${colorClass}">${message}</span>`;
    
    // Only append if diagnosticLog exists (it's hidden on mobile)
    if (diagnosticLog) {
        diagnosticLog.appendChild(logEntry);
        diagnosticLog.scrollTop = diagnosticLog.scrollHeight;
    }
}

function appendMessage(text, isUser) {
    const row = document.createElement("div");
    row.className = `message-row flex ${isUser ? "justify-end" : "justify-start"}`;
    
    const bubble = document.createElement("div");
    bubble.className = `${isUser ? "user-msg" : "bot-msg"} max-w-[80%] p-3 text-sm md:text-base shadow-lg`;
    bubble.textContent = text;
    
    row.appendChild(bubble);
    chatContainer.appendChild(row);
    chatContainer.scrollTop = chatContainer.scrollHeight;
    
    return bubble; // Return the DOM element so we can append text to it during the stream
}

// --- CORE LOGIC ---
async function handleSend() {
    const message = chatInput.value.trim();
    if (!message) return;

    // 1. Update UI instantly
    chatInput.value = "";
    chatInput.style.height = "auto"; // Reset textarea height
    appendMessage(message, true);
    addLog(`User sent: "${message.substring(0, 20)}..."`, "info");
    
    // Create an empty bot bubble to fill via stream
    const botBubble = appendMessage("", false);
    
    // 2. Disable input during generation to prevent race conditions
    chatInput.disabled = true;
    sendBtn.disabled = true;

    try {
        addLog("Initiating Swarm execution...", "system");
        
        // 3. Make the Fetch request
        const response = await fetch(API_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                session_id: sessionId,
                message: message
            })
        });

        if (!response.ok) throw new Error(`HTTP Error: ${response.status}`);

        // 4. Manual SSE Stream Parsing
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            
            // Decode the byte chunk into text and add it to our buffer
            buffer += decoder.decode(value, { stream: true });
            
            // SSE events are separated by double newlines
            let lines = buffer.split('\n\n');
            
            // The last item in the array might be an incomplete chunk, keep it in the buffer
            buffer = lines.pop(); 

            for (let line of lines) {
                if (line.startsWith("data: ")) {
                    const dataStr = line.substring(6);
                    try {
                        const data = JSON.parse(dataStr);
                        
                        // Handle Swarm Status Updates
                        if (data.status) {
                            if (data.status === "analyzing_intent") addLog("Agent 1: Analyzing cognition...", "system");
                            if (data.status === "gathering_context") addLog("Agent 2/3: Fetching FAISS & Live Web...", "warning");
                            if (data.status === "streaming_response") addLog("Agent 4: Streaming Core personality...", "success");
                            if (data.status === "done") addLog("Generation complete. DB updated.", "success");
                        } 
                        // Handle LLM Text Chunks
                        else if (data.chunk) {
                            botBubble.textContent += data.chunk;
                            chatContainer.scrollTop = chatContainer.scrollHeight;
                        }
                    } catch (e) {
                        console.error("Failed to parse SSE JSON chunk", e, dataStr);
                    }
                }
            }
        }
    } catch (error) {
        addLog(`Connection failed: ${error.message}`, "error");
        botBubble.textContent = "I'm having trouble connecting right now... give me a second. 💔";
    } finally {
        // 5. Re-enable inputs
        chatInput.disabled = false;
        sendBtn.disabled = false;
        chatInput.focus();
    }
}

// --- EVENT LISTENERS ---
sendBtn.addEventListener("click", handleSend);

chatInput.addEventListener("keydown", (e) => {
    // Send on Enter, allow Shift+Enter for newlines
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        handleSend();
    }
});

// Auto-resize textarea
chatInput.addEventListener("input", function() {
    this.style.height = "auto";
    this.style.height = (this.scrollHeight) + "px";
});

addLog("Frontend modules loaded successfully.", "success");