---
title: 'Home'
date: 2023-10-24
type: landing

design:
  # Default section spacing
  spacing: "3rem"

sections:
  - block: hero
    content:
      title: "Reduced Basis Methods: From Theory to Implementation"
      text: 
      announcement:
        text: 
        link:
          text: 
          url: 
    design:
      no_padding: true
      spacing:
        padding: [0, 0, 0, 0]
        margin: [0, 0, 0, 0]
      # For full-screen, add `min-h-screen` below
      css_class: "zellige-hero"
      background:
        color: ""
        image:
          # Add your image background to `assets/media/`.
          filename: ""
          filters:
            brightness: 0.5
  - block: features
    id: features
    content:
      title: Main features
      text: |
        This website provides a pedagogical introduction to Reduced Basis Methods, combining mathematical theory with practical numerical examples. The focus is on understanding how each method works, and on identifying the most suitable approach for a given problem, rather than on optimizing its implementation.

      items:
        - name: Reduced Basis Methods
          icon: magnifying-glass
          description: Explore different methods and identify the most suitable approach for your problem.

        - name: Mathematical Foundations
          icon: book-open
          description: Discover the mathematical principles and algorithms underlying each method.

        - name: Python Notebooks
          icon: code-bracket
          description: Experiment with concrete numerical examples, including driven cavity, Helmholtz and advection-diffusion problems.

    design:
      css_class: "rbm-features"
  - block: cta-card
    content:
      title: "Reduced Basis Methods"
      text: This website provides a basic introduction to Reduced Basis Methods (RBM). They aim at reducing the runtimes of classical methods of resolution (e.g. finite elements method) for parameterized partial differential equations when they have to be solved for many different parameter values. They have many applications arising from engineering and applied sciences, such as real-time simulation or calibration problems. For each RBM, a short description with links to several articles is presented, and simple applications in Python notebooks and links to other computational langages (such as Fenics/Feel++/FreeFem++) are provided. 
      button:
        text: Get Started
        url: /docs/
    design:
      card:
        # Card background color (CSS class)
        css_class: "rbm-card"
        css_style: "background-color: #205B56"
  - block: markdown
    content:
      title: ""
      text: |
        **Contact:** elise.grosjean\@ensta.fr — ENSTA
    design:
      spacing:
        padding: ["30px", "0", "30px", "0"]
---
