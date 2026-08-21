// Tiny server:
//  - serves index.html and static files
//  - POST /api/movie uses the Google Gemini API (@google/genai) to look up movie info,
//    keeping GEMINI_API_KEY in .env so it is NEVER exposed to the browser
// Requires Node.js 18+ (built-in fetch). Run:  node server.js

const http = require('http');
const fs = require('fs');
const path = require('path');

// This is a CommonJS project: load .env BEFORE anything reads process.env.
require('dotenv').config({ quiet: true });

const { GoogleGenAI, Type } = require('@google/genai');

if (typeof fetch !== 'function') {
    console.error('This server requires Node.js 18 or newer (built-in fetch). Current version: ' + process.version);
    process.exit(1);
}

const ROOT = __dirname;

// Fallback for edge cases dotenv can miss (e.g. a UTF-8 BOM at the start of the file,
// or an "export " prefix). Only fills variables that are still unset. Values are never logged.
(function loadEnvFallback() {
    const envPath = path.join(ROOT, '.env');
    if (!fs.existsSync(envPath)) return;
    let content = fs.readFileSync(envPath, 'utf8');
    if (content.charCodeAt(0) === 0xfeff) content = content.slice(1);
    for (const line of content.split(/\r?\n/)) {
        const trimmed = line.trim();
        if (!trimmed || trimmed.startsWith('#')) continue;
        const eq = trimmed.indexOf('=');
        if (eq === -1) continue;
        const key = trimmed.slice(0, eq).trim().replace(/^export\s+/, '');
        let value = trimmed.slice(eq + 1).trim();
        if ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'"))) {
            value = value.slice(1, -1);
        }
        if (key && !(key in process.env)) process.env[key] = value;
    }
})();

const PORT = Number(process.env.PORT) || 3000;
// NOTE: gemini-2.5-flash was retired for new API keys by Google (404 NOT_FOUND).
// Default updated to the currently available model; override with GEMINI_MODEL in .env.
const GEMINI_MODEL = process.env.GEMINI_MODEL || 'gemini-3.6-flash';

const MIME = {
    '.html': 'text/html; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.js': 'application/javascript; charset=utf-8',
    '.json': 'application/json; charset=utf-8',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.svg': 'image/svg+xml',
    '.ico': 'image/x-icon'
};

function log(...args) {
    console.log(`[${new Date().toISOString()}]`, ...args);
}

// Returns an error message safe to show/log: never contains the API key.
function safeDetail(err) {
    const key = process.env.GEMINI_API_KEY || '';
    let msg = err && err.message ? String(err.message) : String(err);
    if (key) msg = msg.split(key).join('[REDACTED]');
    return msg.slice(0, 500);
}

function sendJson(res, status, payload) {
    log('Final response sent to frontend | status:', status);
    res.writeHead(status, {
        'Content-Type': 'application/json; charset=utf-8',
        'Cache-Control': 'no-store',
        'Access-Control-Allow-Origin': '*'
    });
    res.end(JSON.stringify(payload));
}

function serveStatic(req, res, pathname) {
    if (pathname === '/') pathname = '/index.html';
    const filePath = path.normalize(path.join(ROOT, pathname));
    if (!filePath.startsWith(ROOT)) {
        res.writeHead(403, { 'Content-Type': 'text/plain' });
        return res.end('Forbidden');
    }
    fs.readFile(filePath, (err, data) => {
        if (err) {
            res.writeHead(404, { 'Content-Type': 'text/plain' });
            return res.end('Not found');
        }
        const ext = path.extname(filePath).toLowerCase();
        const headers = { 'Content-Type': MIME[ext] || 'application/octet-stream' };
        // Never let the browser serve a stale page from cache
        if (ext === '.html') headers['Cache-Control'] = 'no-store';
        res.writeHead(200, headers);
        res.end(data);
    });
}

function readJsonBody(req, limitBytes = 10 * 1024) {
    return new Promise((resolve, reject) => {
        let size = 0;
        const chunks = [];
        req.on('data', chunk => {
            size += chunk.length;
            if (size > limitBytes) {
                reject(new Error('body too large'));
                req.destroy();
                return;
            }
            chunks.push(chunk);
        });
        req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
        req.on('error', reject);
    });
}

// --- Gemini movie lookup ---

let geminiClient = null;

function getGeminiClient() {
    if (!geminiClient) {
        const options = { apiKey: process.env.GEMINI_API_KEY };
        const httpOptions = {};
        // Optional override, useful for testing/proxies
        if (process.env.GEMINI_BASE_URL) httpOptions.baseUrl = process.env.GEMINI_BASE_URL;
        if (Object.keys(httpOptions).length) options.httpOptions = httpOptions;
        geminiClient = new GoogleGenAI(options);
    }
    return geminiClient;
}

const SYSTEM_INSTRUCTION = [
    'You are a factual movie information assistant. The user gives you the name of a movie.',
    'Return only well-known, verifiable facts about that single movie. Never invent information.',
    'Rules:',
    '- If you cannot confidently identify the movie, set "found" to false and leave every other field empty.',
    '- If you are not confident about a specific field (release year, genre, actors, director, rating), leave that field empty instead of guessing.',
    '- "summary": 2-3 sentence plot summary, no major spoilers.',
    '- "releaseYear": the year of the original theatrical release, e.g. "2014".',
    '- "genre": up to 3 genres.',
    '- "mainActors": up to 4 lead actor names.',
    '- "director": the director name(s).',
    '- "rating": an IMDb-style rating formatted like "8.6/10", or empty if you are not sure.',
    '- "whyYouMightLikeIt": 1-2 sentences describing what kind of viewer would enjoy this movie.'
].join('\n');

const MOVIE_SCHEMA = {
    type: Type.OBJECT,
    properties: {
        found: { type: Type.BOOLEAN },
        title: { type: Type.STRING },
        summary: { type: Type.STRING },
        releaseYear: { type: Type.STRING },
        genre: { type: Type.ARRAY, items: { type: Type.STRING } },
        mainActors: { type: Type.ARRAY, items: { type: Type.STRING } },
        director: { type: Type.STRING },
        rating: { type: Type.STRING },
        whyYouMightLikeIt: { type: Type.STRING }
    },
    required: ['found', 'title', 'summary', 'releaseYear', 'genre', 'mainActors', 'director', 'rating', 'whyYouMightLikeIt'],
    propertyOrdering: ['found', 'title', 'summary', 'releaseYear', 'genre', 'mainActors', 'director', 'rating', 'whyYouMightLikeIt']
};

function cleanField(value) {
    if (typeof value !== 'string') return null;
    const trimmed = value.trim();
    return trimmed ? trimmed : null;
}

function cleanList(value, maxItems) {
    if (!Array.isArray(value)) return [];
    return value
        .map(item => (typeof item === 'string' ? item.trim() : ''))
        .filter(Boolean)
        .slice(0, maxItems);
}

async function askGeminiAboutMovie(movieName) {
    const ai = getGeminiClient();
    log('Gemini request started | model:', GEMINI_MODEL, '| movie:', movieName);
    const started = Date.now();
    const response = await ai.models.generateContent({
        model: GEMINI_MODEL,
        contents: `Movie: ${movieName}`,
        config: {
            systemInstruction: SYSTEM_INSTRUCTION,
            responseMimeType: 'application/json',
            responseSchema: MOVIE_SCHEMA,
            temperature: 0.2
        }
    });
    log(`Gemini request completed in ${Date.now() - started} ms`);

    const finishReason = response.candidates && response.candidates[0]
        ? response.candidates[0].finishReason
        : undefined;
    let text = '';
    try { text = (response.text || '').trim(); } catch (err) { text = ''; }
    log('Gemini response received | finishReason:', finishReason || 'n/a', '| chars:', text.length);

    if (!text) {
        throw new Error(`Gemini returned an empty response (finishReason: ${finishReason || 'unknown'}).`);
    }
    // Defensive: strip markdown fences if the model adds them anyway
    text = text.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '');
    try {
        return JSON.parse(text);
    } catch (err) {
        throw new Error(`Gemini returned a non-JSON response (finishReason: ${finishReason || 'unknown'}).`);
    }
}

async function handleMovieApi(req, res) {
    log('Request received:', req.method, req.url);

    if (req.method !== 'POST') {
        return sendJson(res, 405, { success: false, error: 'Method not allowed. Use POST with a JSON body.' });
    }

    if (!process.env.GEMINI_API_KEY) {
        return sendJson(res, 500, {
            success: false,
            error: 'Movie service is not configured. Add your GEMINI_API_KEY to the .env file and restart the server.'
        });
    }

    let raw;
    try {
        raw = await readJsonBody(req);
    } catch (err) {
        return sendJson(res, 400, { success: false, error: 'Invalid request body.' });
    }

    let body;
    try {
        body = JSON.parse(raw || '{}');
    } catch (err) {
        return sendJson(res, 400, { success: false, error: 'Invalid JSON in request body.' });
    }

    const movieName = typeof body.movie === 'string' ? body.movie.trim() : '';
    log('Movie name received:', movieName || '(empty)');
    if (!movieName) {
        return sendJson(res, 400, { success: false, error: 'Please enter a movie name.' });
    }
    if (movieName.length > 200) {
        return sendJson(res, 400, { success: false, error: 'Movie name is too long.' });
    }

    let data;
    try {
        data = await askGeminiAboutMovie(movieName);
    } catch (err) {
        // Surface the REAL error to the frontend (key redacted), with a friendly message too.
        const detail = safeDetail(err);
        log('Gemini/API error:', detail);
        return sendJson(res, 502, {
            success: false,
            error: 'Could not reach the AI movie service. Please try again.',
            detail
        });
    }

    log('Gemini response received | found:', data && data.found, '| title:', data && data.title);
    if (!data || typeof data !== 'object' || data.found !== true) {
        return sendJson(res, 404, {
            success: false,
            error: "Sorry, I couldn't find reliable information about this movie. Please check the movie name and try again."
        });
    }

    sendJson(res, 200, {
        success: true,
        title: cleanField(data.title) || movieName,
        summary: cleanField(data.summary),
        releaseYear: cleanField(data.releaseYear),
        genre: cleanList(data.genre, 3),
        mainActors: cleanList(data.mainActors, 4),
        director: cleanField(data.director),
        rating: cleanField(data.rating),
        whyYouMightLikeIt: cleanField(data.whyYouMightLikeIt)
    });
}

const server = http.createServer((req, res) => {
    let url;
    try {
        url = new URL(req.url, `http://${req.headers.host || 'localhost'}`);
    } catch (err) {
        res.writeHead(400, { 'Content-Type': 'text/plain' });
        return res.end('Bad request');
    }

    // CORS: allows the page to call this API even if served from another origin/port.
    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
    if (req.method === 'OPTIONS') {
        res.writeHead(204);
        return res.end();
    }

    // Normalize: treat "/api/movie/" exactly like "/api/movie"
    const pathname = url.pathname.replace(/\/+$/, '') || '/';

    if (pathname === '/api/movie') {
        handleMovieApi(req, res).catch(err => {
            log('Unexpected server error:', safeDetail(err));
            sendJson(res, 500, { success: false, error: 'Unexpected server error. Please try again.' });
        });
        return;
    }

    // Unknown API paths must return JSON, never fall through to static-file handling
    if (pathname.startsWith('/api/')) {
        sendJson(res, 404, { success: false, error: 'API route not found. Use POST /api/movie.' });
        return;
    }

    if (req.method !== 'GET' && req.method !== 'HEAD') {
        res.writeHead(405, { 'Content-Type': 'text/plain' });
        return res.end('Method not allowed');
    }
    serveStatic(req, res, url.pathname);
});

server.listen(PORT, () => {
    console.log(`Server running at http://localhost:${PORT}`);
    console.log(`Movie lookups powered by Google Gemini (${GEMINI_MODEL})`);

    // Safe startup check: reports only WHETHER the key was detected, never its value.
    if (process.env.GEMINI_API_KEY) {
        console.log('Gemini API key loaded successfully.');
    } else {
        console.log('Gemini API key is missing.');
        const envFiles = fs.readdirSync(ROOT).filter(f => f.toLowerCase().startsWith('.env'));
        if (!envFiles.includes('.env')) {
            console.log(`Hint: no file named exactly ".env" was found in: ${ROOT}`);
            if (envFiles.length) console.log(`Files found instead: ${envFiles.join(', ')}`);
        } else {
            console.log('Hint: a .env file exists, but no GEMINI_API_KEY entry was found inside it.');
        }
    }
});
