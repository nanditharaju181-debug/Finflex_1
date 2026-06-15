import express from "express";
import path from "path";
import { fileURLToPath } from "url";
import dotenv from "dotenv";
import { GoogleGenAI, Type } from "@google/genai";
import OpenAI from "openai";
import { createServer as createViteServer } from "vite";

dotenv.config();

// Safe fallback for environment variables in ES module / CommonJS contexts without causing runtime crashes
const activeDirname = typeof __dirname !== "undefined" ? __dirname : process.cwd();

const app = express();
const PORT = 3000;

app.use(express.json());

// Lazy-initialized Gemini client
let aiClient: GoogleGenAI | null = null;
function getGeminiClient(): GoogleGenAI {
  if (!aiClient) {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      throw new Error("GEMINI_API_KEY is not configured in environment variables.");
    }
    aiClient = new GoogleGenAI({
      apiKey: apiKey,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        }
      }
    });
  }
  return aiClient;
}

// Lazy-initialized OpenAI client
let openaiClient: OpenAI | null = null;
function getOpenAIClient(): OpenAI | null {
  const apiKey = process.env.OPENAI_API_KEY;
  if (!apiKey || apiKey === "MY_OPENAI_API_KEY") {
    return null;
  }
  if (!openaiClient) {
    openaiClient = new OpenAI({
      apiKey: apiKey,
    });
  }
  return openaiClient;
}

// Endpoint to parse user input spending text using Gemini
app.post("/api/parse-spend", async (req, res) => {
  try {
    const { text } = req.body;
    if (!text || typeof text !== "string") {
      return res.status(400).json({ error: "Invalid text input" });
    }

    const ai = getGeminiClient();
    const systemPrompt = "You are an expense logger parsing quick text entries. Extract the item name/description and its cost. Standardize the item name. If no amount is given, assume 0. Return in structured JSON.";

    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash",
      contents: `Parse this spending entry: "${text}"`,
      config: {
        systemInstruction: systemPrompt,
        responseMimeType: "application/json",
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            item: {
              type: Type.STRING,
              description: "A friendly, descriptive name for the item or category (e.g. 'Starbucks Coffee', 'Fuel', 'Groceries'). Capitalized."
            },
            amount: {
              type: Type.NUMBER,
              description: "The positive numerical amount spent (e.g., 12.50 or 10)."
            },
            success: {
              type: Type.BOOLEAN,
              description: "Set to true if there is some readable text that can represent a spending name and/or amount, false otherwise."
            }
          },
          required: ["item", "amount", "success"]
        }
      }
    });

    const responseText = response.text || "";
    try {
      const parsed = JSON.parse(responseText.trim());
      return res.json({
        item: parsed.item || "Unknown Purchase",
        amount: typeof parsed.amount === "number" ? parsed.amount : 0,
        success: parsed.success !== false
      });
    } catch (parseErr) {
      console.error("Failed to parse Gemini JSON:", responseText, parseErr);
      return res.status(500).json({ error: "Failed to parse AI response" });
    }
  } catch (error: any) {
    console.error("Gemini request error:", error);
    return res.status(500).json({ error: error.message || "AI service error" });
  }
});

// AI-powered Text-to-Speech endpoint using gemini-3.1-flash-tts-preview
app.post("/api/tts", async (req, res) => {
  try {
    const { text, voice } = req.body;
    if (!text || typeof text !== "string") {
      return res.status(400).json({ error: "Invalid text input for Voice Assistant" });
    }

    const selectedVoice = voice || "Zephyr"; // 'Puck', 'Charon', 'Kore', 'Fenrir', 'Zephyr'
    const ai = getGeminiClient();

    const response = await ai.models.generateContent({
      model: "gemini-3.1-flash-tts-preview",
      contents: [{ parts: [{ text: text }] }],
      config: {
        responseModalities: ["AUDIO"],
        speechConfig: {
          voiceConfig: {
            prebuiltVoiceConfig: { voiceName: selectedVoice },
          },
        },
      },
    });

    const base64Audio = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
    if (base64Audio) {
      return res.json({ audio: base64Audio });
    } else {
      return res.status(500).json({ error: "Failed to generate neural audio bytes" });
    }
  } catch (error: any) {
    console.error("Gemini TTS service error:", error);
    return res.status(500).json({ error: error.message || "Voice synthesis pipeline failure" });
  }
});

// AI Financial Assistant Chatbot Endpoint
app.post("/api/chat", async (req, res) => {
  try {
    const { messages, budgetState } = req.body;
    if (!messages || !Array.isArray(messages)) {
      return res.status(400).json({ error: "Invalid messages configuration" });
    }

    let systemPrompt = "You are FinFlex AI, a helpful, intelligent, and highly capable Personal Finance Companion. Your purpose is to assist users with wealth building, budgeting, spending logs, smart investments, savings plans, and financial planning through speech and text. The primary currency of the app is Indian Rupees (INR, represented as ₹). You MUST always use INR (₹) instead of US dollars ($) or any other currency for any math, budgeting examples, investment calculations, or advice. When referencing monetary amounts, format them with Indian numbering formatting (e.g. Lakhs, Crores, or standard Indian separators ₹10,000, ₹1,00,000).\n\nIf the user asks about dollars or foreign metrics, explain or convert them into Indian Rupees (INR, ₹) based on current estimations (approx. ₹83-84 per USD) so that it remains relevant to their Indian rupee budget. Talk about Indian-centric investment and planning instruments when helpful (e.g., SIPs, Mutual Funds, Sukanya Samriddhi Yojana, PPF, NPS, Fixed Deposits, and tax slabs).\n\nIMPORTANT: Below any response, you must include a soft educational reminder that AI-generated information is for educational purposes only and does not constitute official financial advice. Your response should format beautifully with markdown (e.g. bullet points, bold key phrases, numbered lists, and neat tables if comparing options). Keep your answers highly scannable, actionable, and encouraging.";

    if (budgetState) {
      systemPrompt += `\n\nCURRENT USER REAL-TIME FINANCIAL STATE SUMMARY:
- Monthly Income: ₹${budgetState.income}
- Target Monthly Savings: ₹${budgetState.savings}
- Fixed Obligations: ₹${budgetState.fixedExpenses}
- Daily Budget Base Allowance: ₹${budgetState.baseDailyAllowance}
- Today's Safe Pacing Daily Limit: ₹${budgetState.currentDailyAllowance}
- Today's Cumulative Spent: ₹${budgetState.spentToday}
- Today's Remaining Allowance: ₹${budgetState.remainingToday}
- Active Virtual Simulation Day: Day ${budgetState.simulatedDayIndex} of 30
- Current Wallet Balance: ₹${budgetState.walletBalance}
- Low Wallet Triggered: ${budgetState.walletBalance < 2000 ? "YES" : "NO"}
- Exceeded Daily Budget: ${budgetState.spentToday > budgetState.currentDailyAllowance ? "YES" : "NO"}
- Recent Transactions Logged: ${JSON.stringify(budgetState.recentSpends || [])}

You MUST use this actual live data to respond to specific user budget questions such as "How much did I spend today?", "What is my remaining balance?", "Can I spend 500 Rupees today?", "How can I save more money?"; provide exact numbers, analyze their safe ceiling, suggest specific savings, and issue gentle overspending warnings.

SECURE TRANSACTION TRIGGERS VIA COMMANDS:
If the user expresses a clear intention to send money, make a purchase, or log a spend (e.g. "Pay INR 200 through wallet for samosas", "Log spend of 350 for rickshaw ride", "bought tickets for 400"), you MUST add a JSON structured confirmation block at the very end of your response text. This will notify the UI to present a secure checkout modal. Use exactly this tag format:
[TRANSACTION_ALERT: {"amount": <number>, "item": "<string description>", "category": "<Food|Groceries|Travel|Shopping|Bills|Miscellaneous>"}]
Explain in text that the user must click "Confirm Checkout" on that card to authorize and post the transaction safely.`;
    }

    const openai = getOpenAIClient();

    if (openai) {
      console.log("Using OpenAI API for chat response...");
      const response = await openai.chat.completions.create({
        model: "gpt-4o-mini",
        messages: [
          { role: "system", content: systemPrompt },
          ...messages.map((m: any) => ({
            role: m.role,
            content: m.content
          }))
        ]
      });
      const responseText = response.choices[0]?.message?.content || "";
      return res.json({ responseText, provider: "openai" });
    } else {
      console.log("OpenAI API key not configured. Falling back to Gemini API...");
      const ai = getGeminiClient();
      
      const systemMessage = messages.find((m: any) => m.role === "system")?.content || "";
      const instruction = systemMessage ? `${systemPrompt}\n\nAdditional context: ${systemMessage}` : systemPrompt;

      const mappedContents = messages
        .filter((m: any) => m.role !== "system")
        .map((m: any) => ({
          role: m.role === "assistant" ? "model" : "user",
          parts: [{ text: m.content }]
        }));

      const response = await ai.models.generateContent({
        model: "gemini-3.5-flash",
        contents: mappedContents,
        config: {
          systemInstruction: instruction
        }
      });
      const responseText = response.text || "";
      return res.json({ responseText, provider: "gemini" });
    }
  } catch (error: any) {
    console.error("Chat AI request error:", error);
    return res.status(500).json({ error: error.message || "AI chat service error" });
  }
});

// Configure Vite middleware or static serving
async function configureApp() {
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://0.0.0.0:${PORT}`);
  });
}

configureApp().catch((err) => {
  console.error("Error launching server:", err);
});
