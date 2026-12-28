ifeq ($(OS),Windows_NT)
PYTHON=.venv/Scripts/python.exe
else
PYTHON=.venv/bin/python
endif
export PYTHONPATH=.

.PHONY: lexicon test run demo serve

lexicon:
	$(PYTHON) scripts/write_lexicon.py

test:
	$(PYTHON) -m unittest discover -s tests -v

run: lexicon
	$(PYTHON) -m sml.pipeline

demo:
	$(PYTHON) -m sml.demo --text "I have had a fever and a bad cough, but I deny chest pain. My mother has a headache."

serve:
	$(PYTHON) -m sml.serve
