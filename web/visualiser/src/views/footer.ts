// The credit line: Fortitude Omnis Group, and the other things we make. Every link carries
// the UTM tags that say where the visit came from.

export interface FooterLink {
  label: string;
  url: string;
  blurb: string;
}

export const COMPANY: FooterLink = {
  label: 'Fortitude Omnis Group',
  url: 'https://fortitude-omnis.group',
  blurb: 'The company behind OmnisLens',
};

/** Products and projects with a URL that is in this repository. Add the others here when
 *  their addresses are settled; do not guess them. */
export const PRODUCTS: FooterLink[] = [
  {
    label: 'AttentionSpan',
    url: 'https://attentionspan.fortitude-omnis.group/',
    blurb: 'The browser demo this visualiser grew from',
  },
  {
    label: 'OmnisLens on GitHub',
    url: 'https://github.com/Fortitude-Group/OmnisLens',
    blurb: 'Source code for this engine',
  },
  // TODO(lead): add the remaining Fortitude products once their public URLs are confirmed.
  // None are named anywhere in this repository, so none are invented here.
];

export function withUtm(url: string): string {
  const u = new URL(url);
  u.searchParams.set('utm_source', 'omnislens');
  u.searchParams.set('utm_medium', 'visualiser');
  return u.toString();
}

function anchor(l: FooterLink): HTMLAnchorElement {
  const a = document.createElement('a');
  a.href = withUtm(l.url);
  a.textContent = l.label;
  a.title = l.blurb;
  a.target = '_blank';
  a.rel = 'noopener';
  return a;
}

export function renderFooter(el: HTMLElement): void {
  const by = document.createElement('span');
  by.className = 'by';
  by.append(anchor({ ...COMPANY, label: 'by Fortitude Omnis Group' }));
  const more = document.createElement('span');
  more.className = 'more';
  more.append('Also from us: ');
  PRODUCTS.forEach((p, i) => {
    if (i) more.append(' · ');
    more.append(anchor(p));
  });
  el.replaceChildren(by, more);
}
