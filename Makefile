# TPU systolic array - one-command build / test targets
#
#   make sim        full regression (unit + 4x4/8x8/16x16 top + MNIST)
#   make quick      fast smoke run (fewer random seeds)
#   make unit       PE / post_proc / skew buffer unit tests
#   make top        top-level tests on the 8x8 array
#   make mnist      quantized MNIST inference on the simulated 8x8 TPU
#   make train      retrain + re-export the INT8 MNIST model (sw/export/)
#   make wave       plain-SV testbench -> VCD (+ PNG render); opens GTKWave if installed
#   make lint       Verilator -Wall lint of all RTL
#   make synth      Yosys Xilinx-7 synthesis -> docs/synthesis_report.md
#   make clean

PYTHON      ?= python3
TILED_SEEDS ?= 1000
MNIST_IMAGES ?= 100
RTL := rtl/pe.sv rtl/skew_buffer.sv rtl/systolic_array.sv rtl/post_proc.sv \
       rtl/tpu_controller.sv rtl/tpu_top.sv

export TILED_SEEDS MNIST_IMAGES

.PHONY: sim quick unit top mnist train wave lint synth clean

sim: lint
	$(PYTHON) -m pytest -v tb/test_runner.py

quick:
	TILED_SEEDS=25 $(PYTHON) -m pytest -v tb/test_runner.py

unit:
	$(PYTHON) -m pytest -v tb/test_runner.py -k "pe or post_proc or skew"

top:
	$(PYTHON) -m pytest -v tb/test_runner.py -k top_n8

mnist:
	$(PYTHON) -m pytest -v -s tb/test_runner.py -k mnist

train:
	$(PYTHON) sw/train_mnist_int8.py

wave:
	mkdir -p sim_build/wave
	iverilog -g2012 -o sim_build/wave/tb_wave.vvp -s tb_wave $(RTL) tb/tb_wave.sv
	vvp -n sim_build/wave/tb_wave.vvp
	$(PYTHON) scripts/plot_waveform.py sim_build/wave/tpu_wave.vcd docs
	@command -v gtkwave >/dev/null && gtkwave sim_build/wave/tpu_wave.vcd || \
	  echo "VCD at sim_build/wave/tpu_wave.vcd (install GTKWave to browse it)"

lint:
	verilator --lint-only -Wall -Wno-DECLFILENAME --top-module tpu_top $(RTL)

synth:
	$(PYTHON) scripts/synth_report.py

clean:
	rm -rf sim_build results.xml __pycache__ tb/__pycache__ .pytest_cache
