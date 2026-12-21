// Lexicon classifier that tags a prompt token as directive, task, or context.
// Directive = words that steer *how* the model answers (verbs, format, style, length).
// Task = the content/subject the answer is about. Context = glue and punctuation.

export type Category = 'directive' | 'task' | 'context';

export const CATEGORY_COLOR: Record<Category, string> = {
  directive: '#f472b6', // pink — the steering words
  task: '#38bdf8', // blue — the subject
  context: '#64748b', // slate — glue
};

// Imperative verbs and format/style/length words that shape the response.
const DIRECTIVE = new Set([
  'answer', 'explain', 'describe', 'define', 'compare', 'contrast', 'summarise', 'summarize',
  'list', 'name', 'give', 'tell', 'show', 'write', 'translate', 'rewrite', 'classify', 'rate',
  'rank', 'sort', 'count', 'calculate', 'compute', 'solve', 'prove', 'outline', 'draft',
  'suggest', 'recommend', 'generate', 'create', 'produce', 'return', 'output', 'respond',
  'briefly', 'brief', 'short', 'shortly', 'concise', 'concisely', 'detailed', 'detail',
  'verbose', 'verbosely', 'step', 'steps', 'bullet', 'bullets', 'point', 'points', 'json',
  'markdown', 'table', 'word', 'words', 'sentence', 'sentences', 'paragraph', 'paragraphs',
  'line', 'lines', 'format', 'formatted', 'only', 'exactly', 'precisely', 'just', 'simply',
  'please', 'must', 'should', 'don', 'do', 'act', 'pretend', 'roleplay', 'style', 'tone',
  'formal', 'informal', 'casual', 'professional', 'friendly', 'polite',
]);

// Low-signal glue: articles, prepositions, pronouns, conjunctions, common punctuation.
const CONTEXT = new Set([
  'the', 'a', 'an', 'of', 'in', 'on', 'to', 'for', 'and', 'or', 'but', 'with', 'as', 'at',
  'by', 'from', 'is', 'are', 'was', 'were', 'be', 'this', 'that', 'these', 'those', 'it',
  'its', 'me', 'my', 'you', 'your', 'we', 'our', 'i', 's', 't', 'll', 're', 've', 'm',
]);

/** Categorise one decoded token. Punctuation and numbers fall to context. */
export function classify(text: string): Category {
  const w = text.trim().toLowerCase().replace(/^[^a-z0-9]+|[^a-z0-9]+$/g, '');
  if (!w) return 'context'; // pure punctuation / whitespace
  if (/^\d+$/.test(w)) return 'context'; // bare numbers read as quantifiers, not subject
  if (DIRECTIVE.has(w)) return 'directive';
  if (CONTEXT.has(w)) return 'context';
  return 'task'; // default: content-bearing word
}

export const CATEGORIES: Category[] = ['directive', 'task', 'context'];
