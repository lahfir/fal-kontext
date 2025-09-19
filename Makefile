.PHONY: run gif mp4 format

run:
	python app.py

gif:
	bash scripts/ffmpeg.sh $(FRAMES_DIR) $(FPS)

mp4:
	bash scripts/ffmpeg.sh $(FRAMES_DIR) $(GIF_FPS) $(MP4_FPS)

format:
	python -m pip install -q black && black app.py kontext
