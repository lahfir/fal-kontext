.PHONY: run gif mp4 format

run:
	python app.py

gif:
	bash scripts/ffmpeg.sh $(FRAMES_DIR) $(FPS)

mp4:
	bash scripts/ffmpeg.sh $(FRAMES_DIR) $(GIF_FPS) $(MP4_FPS)

format:
	python -m pip install -q black && black app.py kontext

cli:
	python app.py --cli --input_dir $(INPUT) --script "$(SCRIPT)" --stabilize --drift_guard --parallax

batch:
	python app.py --cli --input_dir $(INPUT) --script "$(SCRIPT)" --drift_guard --stabilize --enable_clip --fps_mp4 24 --fps_gif 12

report:
	@echo "Most recent report:" && find outputs -name report.json -print | sort | tail -n 1 | xargs cat
