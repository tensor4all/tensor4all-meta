// tensor4all meeting 2026-12-22: agenda
// Build: typst compile --root .. tensor4all20261222-agenda.typ

#set page(
  paper: "presentation-16-9",
  margin: (x: 2cm, y: 1.5cm),
  footer: context [
    #h(1fr)
    #text(size: 14pt, fill: gray)[#counter(page).display()]
  ],
)
#set text(font: "Hiragino Sans", size: 20pt)
#set list(spacing: 0.8em)
#set enum(spacing: 0.9em)

#let main-blue = rgb("#2f6fb3")
#show link: it => text(fill: main-blue)[#it]

#let slide(title, body) = {
  pagebreak()
  text(size: 28pt, weight: "bold")[#title]
  v(0.4em)
  line(length: 100%, stroke: 0.5pt)
  v(0.6em)
  body
}

#align(center + horizon)[
  #image("../branding/logo/svg/tensor4all-wordmark.svg", height: 1.6cm)
  #v(1em)
  #text(size: 40pt, weight: "bold")[tensor4all meeting]
  #v(0.5em)
  #text(size: 22pt, fill: gray)[December 22, 2026]
]

#slide[Agenda][
  #set text(size: 18pt)
  #set enum(spacing: 0.7em)
  #set list(spacing: 0.4em)
  + BoF proposal for ISC 2027
    - scope, supporters, speakers still wanted
  + The reorganized #link("https://tensor4all.org/about.html")[tensor4all.org]
    - core groups, maintainers, recent contributors
  + Software stack: status and outlook for 2027 (#link("https://github.com/tensor4all/tensor4all-meta/blob/main/slides/tensor4all20261222.pdf")[overview])
    - development pace, layers, releases and the tenferro paper
  + The agent swarm
  + Workshop at RIKEN AIP, February 17--18, 2027
  + Organizing the monthly meetings
    - meeting chairs, a volunteer in Europe, two alternating times
]

#slide[BoF proposal for ISC 2027 (draft)][
  #set text(size: 16pt)
  #set list(spacing: 0.55em)
  *Rust in Scientific Computing: Building a Software Stack for HPC*

  - ISC High Performance 2027, June 7--11, Hamburg
  - 60 minutes: introduction, five short talks, 30 minutes of discussion
  - Questions: What is missing for Rust in production HPC? Which interfaces and conventions should be shared? How to handle MPI, threading, GPUs and existing Fortran/C/C++ libraries? What role for AI-assisted development?
  - Support: Jan von Delft (LMU Munich), Xavier Waintal (CEA Grenoble)
  - I am gathering participants with *Timo Betcke* (University College London). Keita Teranishi (Oak Ridge) has agreed to take part.
  - We are still looking for speakers from other communities.
  - Submission deadline: January 21, 2027 (#link("https://isc-hpc.com/submissions/bof/")[ISC BoF page])
]

#slide[The reorganized tensor4all.org][
  - #link("https://tensor4all.org/about.html")[About] now lists the core groups:
    - Waintal group, CEA Grenoble
    - Shinaoka group, Saitama University
    - von Delft group, LMU Munich
    - Liu group and Chen group, HKUST (Guangzhou)
  - It also lists maintainers by repository and recent contributors.
]

#slide[Stack: development velocity][
  #block(height: 1fr, width: 100%, image("figures/20261222/fig0_prs.svg", width: 100%, height: 100%, fit: "contain"))
]

#slide[Stack: layers, each depends only downward][
  #block(height: 1fr, width: 100%, image("figures/20261222/fig1_stack.svg", width: 100%, height: 100%, fit: "contain"))
]

#slide[Stack: outlook for 2027][
  #set text(size: 18pt)
  #set list(spacing: 0.65em)
  *First half*
  - tenferro software paper (March), first tenferro-sci-rs crates, pencil-rs 0.1.0
  - Apple Metal, and CUDA + ROCm in one binary; NUMA support

  *Second half and beyond*
  - Differentiable operations from handwritten physics kernels
  - Pfaffian and other factorizations
  - MPI-distributed Hermitian eigensolver

  *Details:* #link("https://github.com/tensor4all/tensor4all-meta/blob/main/slides/tensor4all20261222.pdf")[ecosystem overview (3 pages)] and #link("https://tensor4all.org/tensor4all-meta/stack/")[stack guide]
]

#slide[Workshop at RIKEN AIP][
  *Reimagining Scientific Computing: Numerical Software in the Era of Agentic AI*

  - February 17--18, 2027, RIKEN AIP, Nihonbashi, Tokyo
  - An informal meetup: talks and plenty of discussion, about 50 people
  - Programme and registration: \
    #link("https://tensor4all.org/workshop-rikenaip-2027/")
]

#slide[Organizing the monthly meetings][
  - Meeting chairs share the work: Zoom, announcement, agenda, reminders, website
    (#link("https://github.com/tensor4all/tensor4all-meta/blob/main/docs/community/monthly-meetings.md")[the chair's job])
  - Asia: Ken Inayoshi
  - Europe: *volunteer wanted*
  - Two alternating times (Vienna): 09:00 and 14:00
]
