"""Page map: shrink a web page to a short numbered list of the things you can click or type into.

Why: on this laptop reading is the cost (see PROGRESS.md, run 1c). A screenshot or raw page is
thousands of tokens; a page map is a few hundred. The model then answers with an id ("click 12"),
not a long reply.

The browser side (EXTRACT_JS) tags each visible control with data-atlas-id and returns plain dicts;
format_map() turns those into lines like:
    [3] textbox "Email" = "a@b.com" (required)
    [7] button "Submit"
"""
from __future__ import annotations

EXTRACT_JS = r"""
() => {
  const SEL = 'a[href],button,input,select,textarea,[role=button],[role=link],[role=checkbox],' +
              '[role=radio],[role=tab],[role=menuitem],[role=combobox],[role=textbox],[contenteditable=true]';
  const clean = s => (s || '').replace(/\s+/g, ' ').trim().slice(0, 80);
  const visible = el => {
    const r = el.getBoundingClientRect(), st = getComputedStyle(el);
    return r.width > 0 && r.height > 0 && st.visibility !== 'hidden' && st.display !== 'none';
  };
  const labelOf = el => {
    if (el.getAttribute('aria-label')) return el.getAttribute('aria-label');
    const lb = el.getAttribute('aria-labelledby');
    if (lb) return lb.split(/\s+/).map(i => (document.getElementById(i) || {}).innerText || '').join(' ');
    if (el.labels && el.labels.length) return Array.from(el.labels).map(l => l.innerText).join(' ');
    const wrap = el.closest('label'); if (wrap) return wrap.innerText;
    return el.placeholder || el.title || el.alt || el.innerText || el.value || el.name || '';
  };
  const roleOf = el => {
    const r = el.getAttribute('role'); if (r) return r;
    const t = el.tagName.toLowerCase();
    if (t === 'a') return 'link';
    if (t === 'select') return 'select';
    if (t === 'textarea') return 'textbox:multiline';
    if (t === 'button') return 'button';
    if (t === 'input') {
      const ty = (el.type || 'text').toLowerCase();
      if (['submit', 'button', 'reset', 'image'].includes(ty)) return 'button';
      if (ty === 'checkbox' || ty === 'radio') return ty;
      if (ty === 'hidden') return null;
      return ty === 'text' ? 'textbox' : 'textbox:' + ty;
    }
    return el.isContentEditable ? 'textbox' : t;
  };
  const out = []; let n = 0;
  for (const el of document.querySelectorAll(SEL)) {
    const role = roleOf(el);
    if (!role || !visible(el) || el.disabled) continue;
    n += 1; el.setAttribute('data-atlas-id', String(n));
    const item = {id: n, role, label: clean(labelOf(el))};
    if (role.startsWith('textbox')) item.value = clean(el.isContentEditable ? el.innerText : el.value);
    if (role === 'checkbox' || role === 'radio') item.checked = !!el.checked;
    if (role === 'select') {
      item.value = clean(el.selectedOptions[0] ? el.selectedOptions[0].text : '');
      item.options = Array.from(el.options).slice(0, 12).map(o => clean(o.text));
    }
    if (el.required || el.getAttribute('aria-required') === 'true') item.required = true;
    out.push(item);
  }
  return {title: document.title, url: location.href, items: out};
}
"""


def format_item(it: dict) -> str:
    s = '[%d] %s "%s"' % (it["id"], it["role"], it.get("label", ""))
    if "value" in it and it["value"]:
        s += ' = "%s"' % it["value"]
    if "checked" in it:
        s += " [x]" if it["checked"] else " [ ]"
    if it.get("options"):
        s += " options: " + " | ".join(o for o in it["options"] if o)
    if it.get("required"):
        s += " (required)"
    return s


def format_map(page: dict) -> str:
    head = "PAGE: %s\nURL: %s" % (page.get("title", ""), page.get("url", ""))
    return head + "\n" + "\n".join(format_item(i) for i in page.get("items", []))


def approx_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token for English/HTML)."""
    return max(1, len(text) // 4)


def read_page(page) -> tuple[dict, str]:
    """Playwright page -> (raw dict, formatted map). Elements get data-atlas-id for acting."""
    data = page.evaluate(EXTRACT_JS)
    return data, format_map(data)


def locator(page, atlas_id: int):
    return page.locator('[data-atlas-id="%d"]' % int(atlas_id))
