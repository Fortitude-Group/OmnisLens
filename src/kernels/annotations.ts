// Parses the annotation header block that opens every kernel .wgsl file
// (contracts/kernel-annotation.md). The demo's "view kernel source" renders both the
// parsed annotation and the verbatim source; a test asserts every shipped kernel has a
// complete, in-bounds header.

export interface KernelAnnotation {
  kernel: string;
  summary: string;
  computes: string;
  workgroup: string; // e.g. "16 x 16 x 1"
  shared: string; // e.g. "4096 bytes"
  features: string; // "none" or a feature list
  eli5: string;
  note?: string;
}

const REQUIRED = ['kernel', 'summary', 'computes', 'workgroup', 'shared', 'features', 'eli5'] as const;
const MULTILINE = new Set(['computes', 'eli5', 'note']);

/** Parse the `// @tag value` header at the top of a WGSL source string. */
export function parseAnnotation(source: string): KernelAnnotation {
  const acc: Record<string, string> = {};
  for (const raw of source.split('\n')) {
    const line = raw.trim();
    if (!line.startsWith('//')) {
      if (line.length === 0) continue; // blank lines inside the header are fine
      break; // first non-comment, non-blank line ends the header
    }
    const m = /^\/\/\s*@(\w+)\s+(.*)$/.exec(line);
    if (!m) continue;
    const tag = m[1]!;
    const value = m[2]!.trim();
    if (acc[tag] !== undefined && MULTILINE.has(tag)) {
      acc[tag] = `${acc[tag]} ${value}`;
    } else {
      acc[tag] = value;
    }
  }

  for (const tag of REQUIRED) {
    if (!acc[tag]) throw new Error(`kernel annotation missing @${tag}`);
  }

  const result: KernelAnnotation = {
    kernel: acc.kernel!,
    summary: acc.summary!,
    computes: acc.computes!,
    workgroup: acc.workgroup!,
    shared: acc.shared!,
    features: acc.features!,
    eli5: acc.eli5!,
  };
  if (acc.note) result.note = acc.note;
  return result;
}

/** Text of a header value before any trailing inline `//` comment. */
function beforeComment(value: string): string {
  const i = value.indexOf('//');
  return (i >= 0 ? value.slice(0, i) : value).trim();
}

/** Product of the `@workgroup` dimensions, for the invocation-floor check. */
export function workgroupProduct(annotation: KernelAnnotation): number {
  const nums = beforeComment(annotation.workgroup).match(/\d+/g)?.map(Number) ?? [];
  return nums.reduce((a, b) => a * b, 1);
}

/** Declared `@shared` bytes, for the storage-floor check. */
export function sharedBytes(annotation: KernelAnnotation): number {
  const m = /(\d+)\s*bytes/.exec(beforeComment(annotation.shared));
  return m ? Number(m[1]) : 0;
}
