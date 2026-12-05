# Duc Bach Song

**My personal website: research reports, and posts about what I learn along the way.**

**[ducbachsong.github.io](https://ducbachsong.github.io)**

I am a software engineer in Tokyo. I work out how to train small language models fast, mostly by writing the
GPU code myself and measuring it. This site is where that work ends up:

- **[Research](https://ducbachsong.github.io/research/).** Reports with my own measurements: what I built, how I
  measured it, and what the numbers say, for example a fused AdamW kernel, a one-kernel gradient norm, launch
  sizes for GPT-2's kernels, and when the H100's Tensor Memory Accelerator pays.
- **[Posts](https://ducbachsong.github.io/posts/).** Notes on what I learn from experience, shorter and less
  formal, each one worked out from small examples with figures. They are grouped by topic: CUDA kernels,
  backward passes, tensor cores, mixed precision, distributed training, GPU hardware, and optimizers.
- **[CV](https://ducbachsong.github.io/cv/)** and **[Contact](https://ducbachsong.github.io/contact/)**.

---

## What changed in the November 2026 redesign

The site started from the Academic Pages template. This redesign makes long technical posts easier to read and
find your way around, and gives the site a cleaner, more modern look.

### Easier to read and use

- **An "On this page" rail.** On wide screens, a post's contents sit beside the text and highlight the section
  you are reading.
- **A Contents box.** The long list of sections at the top of each post now folds into one line, "Contents · N
  sections". It opens when you want it, and it is the way around a post on a phone.
- **Reading aids.** A thin progress bar at the top of the page, and a back-to-top button once you have
  scrolled. Each heading gets a `#` link on hover, so you can share a section.
- **Copy buttons** on code blocks, always visible on touch screens.
- **Figures** are framed cards with their caption underneath. Click one to see it full screen.
- **Phones.** Wide tables, code and equations scroll sideways inside their own box, so the page itself stays
  as wide as the screen.

### A cleaner look

- System fonts, darker text for contrast, and a clearer scale of heading sizes.
- Links in the deeper teal of the site's accent colour, underlined only inside the text.
- A header that stays at the top as you scroll, with a frosted background.
- Tables with a header band, alternating rows and a highlight on the row under the mouse.
- Square corners throughout: no pill or circle shapes.
- A darker, more neutral dark mode.

### Pages

- **Posts.** Each post is a card you can click anywhere on, with one meta line (date · reading time · topic)
  and a three-line summary. The topics are a menu row, like the header, each with its post count.
- **A post's header.** The date, an Updated date if there is one, and the reading time share one line.
- **Contact.** Email is the main card, with a button that copies the address. GitHub, Hugging Face and
  LinkedIn are cards below it. All of them come from `author` in `_config.yml`.

## Bugs fixed

- **The sidebar slid under the footer** at the bottom of long pages, and when it was taller than the window its
  last links could not be reached. It is now sticky inside the page, with its own scrollbar.
- **The footer was pinned over the window** and covered the end of the content. It now comes after the content.
- **Post summaries were invalid HTML** (a paragraph inside a paragraph), which browsers split apart, so styling
  could not reach them. They are now in a `div`.
- **The local preview did not pick up edits** made from Windows to a site served from WSL. Serving with
  `--force_polling` fixes it (see below).

## Running it locally

You need Ruby, Bundler and Node.js. On Linux or WSL: `sudo apt install ruby-dev ruby-bundler nodejs`, then:

```bash
bundle install
bundle exec jekyll serve -l -H localhost
```

The site is then at `http://localhost:4000`, and it rebuilds when a page changes. Changes to `_config.yml` need
a restart.

**From WSL, with the files on the Windows side** (`/mnt/c/...`), Jekyll's file watcher does not see edits made
in Windows. Add `--force_polling`. If `bundle` is not found, add the gem folder to your `PATH`:

```bash
export PATH="$HOME/.local/share/gem/ruby/3.2.0/bin:$PATH"
bundle exec jekyll serve --port 4001 --livereload --livereload-port 35730 --force_polling
```

A full build takes 30 to 80 seconds.

There is also a `Dockerfile`: `docker compose up` serves the site at `http://localhost:4000`.

## The PDFs

Every post and research report has a PDF, `files/pdf/posts/<name>.pdf` or `files/pdf/research/<name>.pdf`, which the
page's **View as PDF** button opens and anyone can link to. GitHub Pages cannot make them, so they are made on your
machine and committed. After writing or changing a post, build the site for production and print the PDFs from it
(Edge or Chrome, from Windows):

```bash
# in WSL: a production build, so the PDFs' links point to the real site
JEKYLL_ENV=production bundle exec jekyll build -d /mnt/c/Users/<you>/site-build
```

```powershell
# in Windows, from the repository
node scripts/make-pdfs.mjs C:\Users\<you>\site-build
```

Only the pages that changed are printed again (`files/pdf/.made.json` keeps track); `--all` prints them all. A page
with no PDF yet shows a **Save as PDF** button instead, which opens the browser's print dialog.

## Where things are

| path | what it holds |
|---|---|
| `_posts/` | the posts, one Markdown file each |
| `_publications/` | the research reports (shown under `/research/`) |
| `_pages/` | the other pages: posts, research, CV, contact, categories |
| `images/<post>/` | each post's figures, as SVG |
| `_sass/layout/_modern.scss` | the redesign's styles, loaded last over the theme's |
| `assets/js/reader.js` | the reading aids: contents, rail, progress bar, heading links, copy buttons, figures |
| `_layouts/single.html`, `_includes/archive-single.html` | a post's page and a post's card in lists |
| `_config.yml` | the site's settings and the author's details |

To undo the redesign's look, remove the `"layout/modern"` line from `assets/css/main.scss` and the `reader.js`
line from `_includes/scripts.html`.

## Credits and license

Built with [Jekyll](https://jekyllrb.com/) on [Academic Pages](https://github.com/academicpages/academicpages.github.io),
a fork of the [Minimal Mistakes](https://mmistakes.github.io/minimal-mistakes/) theme (© 2016 Michael Rose),
both released under the MIT License: see [LICENSE](LICENSE). The posts, reports and figures are my own work.
