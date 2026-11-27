---
layout: single
title: "Contact"
permalink: /contact/
author_profile: true
---

{% assign author = site.author %}

<p class="contact-lead">Questions about a post, a correction, or an idea to work on together: email is the best way to reach me. I am also on the sites below.</p>

<div class="contact-primary">
  <a class="contact-card contact-card--primary" href="mailto:{{ author.email }}">
    <span class="contact-card__icon"><i class="fas fa-envelope" aria-hidden="true"></i></span>
    <span class="contact-card__text">
      <span class="contact-card__label">Email</span>
      <span class="contact-card__value">{{ author.email }}</span>
    </span>
    <span class="contact-card__go" aria-hidden="true">&rarr;</span>
  </a>
  <button type="button" class="contact-copy" data-copy="{{ author.email }}">Copy address</button>
</div>

<h2 class="contact-heading">Elsewhere</h2>

<div class="contact-grid">
  {% if author.github %}
  <a class="contact-card" href="https://github.com/{{ author.github }}" rel="me noopener" target="_blank">
    <span class="contact-card__icon"><i class="fab fa-github" aria-hidden="true"></i></span>
    <span class="contact-card__text">
      <span class="contact-card__label">GitHub</span>
      <span class="contact-card__value">github.com/{{ author.github }}</span>
    </span>
    <span class="contact-card__go" aria-hidden="true">&#8599;</span>
  </a>
  {% endif %}
  {% if author.huggingface %}
  <a class="contact-card" href="https://huggingface.co/{{ author.huggingface }}" rel="me noopener" target="_blank">
    <span class="contact-card__icon"><span class="icon-emoji" aria-hidden="true">&#129303;</span></span>
    <span class="contact-card__text">
      <span class="contact-card__label">Hugging Face</span>
      <span class="contact-card__value">huggingface.co/{{ author.huggingface }}</span>
    </span>
    <span class="contact-card__go" aria-hidden="true">&#8599;</span>
  </a>
  {% endif %}
  {% if author.linkedin %}
  <a class="contact-card" href="https://www.linkedin.com/in/{{ author.linkedin }}" rel="me noopener" target="_blank">
    <span class="contact-card__icon"><i class="fab fa-linkedin" aria-hidden="true"></i></span>
    <span class="contact-card__text">
      <span class="contact-card__label">LinkedIn</span>
      <span class="contact-card__value">linkedin.com/in/{{ author.linkedin }}</span>
    </span>
    <span class="contact-card__go" aria-hidden="true">&#8599;</span>
  </a>
  {% endif %}
</div>
