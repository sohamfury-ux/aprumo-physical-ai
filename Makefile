# Full pipeline on a Linux box:  make all   (training jobs: run under nohup/tmux, logs -> logs/)
PY = python -u
.PHONY: test sysid health reach run study deploy videos all

test:   ; $(PY) -m pytest -q tests
sysid:  ; $(PY) -m physai.sysid
health: ; $(PY) -m physai.health
reach:  ; for v in naive nominal identified_dr actuatornet_dr; do $(PY) -m physai.train train --task reach --algo sac --variant $$v --steps 100000; done
run:    ; for v in naive identified_dr; do $(PY) -m physai.train train --task run --algo ppo --variant $$v --steps 1000000; done
study:  ; $(PY) -m physai.train study --task reach && $(PY) -m physai.train study --task run
deploy: ; $(PY) -m physai.deploy --task reach --run runs/reach_identified_dr && $(PY) -m physai.deploy --task run --run runs/run_identified_dr
videos: ; for r in reach_naive reach_identified_dr; do $(PY) -m physai.train video --task reach --run runs/$$r --hardware; done; \
          for r in run_naive run_identified_dr; do $(PY) -m physai.train video --task run --run runs/$$r --hardware; done
all: test sysid health reach run study deploy videos
