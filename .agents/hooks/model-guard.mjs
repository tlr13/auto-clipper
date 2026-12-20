#!/usr/bin/env node
// Antigravity PreInvocation Model Guard — 100% Gemini & Token-Saver Policy
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const policyPath = path.join(__dirname, 'model-policy.json');

function allow() {
  process.stdout.write('{}\n');
  process.exit(0);
}

function block(message) {
  const payload = {
    injectSteps: [
      {
        errorMessage: {
          userMessage: message,
        },
      },
    ],
    terminationBehavior: 'terminate',
  };
  process.stdout.write(JSON.stringify(payload) + '\n');
  process.exit(0);
}

try {
  const rawInput = fs.readFileSync(0, 'utf8').trim();
  if (!rawInput) allow();

  const event = JSON.parse(rawInput);
  const modelName = String(event.modelName || '').trim();
  const lastUserInput = String(event.lastUserInput || '');
  if (!modelName) allow();

  const policy = fs.existsSync(policyPath)
    ? JSON.parse(fs.readFileSync(policyPath, 'utf8'))
    : { project: 'Project', tier: 'standard', recommended: 'Orchestrator (Neon)' };

  // 1. Strict 100% Gemini policy: always block Claude & other non-Gemini third-party models
  if (/\b(claude|opus|sonnet|haiku|anthropic|gpt|openai)\b/i.test(modelName)) {
    block(
      `[Model Guard - ${policy.project}] Model "${modelName}" diblokir karena project ini dikunci 100% Gemini (tanpa Claude). ` +
      `Silakan ganti model ke rekomendasi: ${policy.recommended}.`
    );
  }

  // Allow explicit per-prompt override for heavy Gemini tiers (e.g. include "[override]" in prompt)
  const hasOverride = /\[(override|force|heavy)\]/i.test(lastUserInput);
  if (hasOverride) allow();

  const isXHighOrMax = /(\bxhigh\b|extra[\s_-]*high|\bextra\b|\bmax\b)/i.test(modelName);
  const isCarbon = /\bcarbon\b/i.test(modelName);
  const tier = String(policy.tier || 'standard').toLowerCase();

  // 2. Prevent accidental quota drain from Extra High / Max across all tiers unless overridden
  if (isXHighOrMax) {
    block(
      `[Model Guard - ${policy.project}] Model "${modelName}" (Extra High/Max) ditahan agar kuota Google AI Pro tidak cepat habis. ` +
      `Rekomendasi harian project ini: ${policy.recommended}. ` +
      `Jika memang butuh Extra High untuk kasus berat, tambahkan kata [override] di prompt Anda.`
    );
  }

  // 3. Prevent accidental Carbon usage on light & standard projects unless overridden
  if (isCarbon && (tier === 'light' || tier === 'standard')) {
    block(
      `[Model Guard - ${policy.project}] Model "${modelName}" (Carbon) terlalu berat untuk profil "${tier}". ` +
      `Rekomendasi hemat kuota: ${policy.recommended}. ` +
      `Tambahkan [override] di prompt jika benar-benar perlu Carbon untuk tugas ini.`
    );
  }

  allow();
} catch {
  // Never break user workflow on malformed stdin
  allow();
}