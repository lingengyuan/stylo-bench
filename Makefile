.PHONY: install run test clean

install:
	pip install -r requirements.txt

run:
	python3 -m stylo_bench.cli --fetch

test:
	python3 -m unittest discover -s tests -v

clean:
	rm -rf __pycache__ stylo_bench/__pycache__ tests/__pycache__ .pytest_cache
