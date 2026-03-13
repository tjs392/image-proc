all: gaussian.so edge_detect.so canny.so

gaussian.so: gaussian.cu
	nvcc -shared -Xcompiler -fPIC -o gaussian.so gaussian.cu

edge_detect.so: edge_detect.cu
	nvcc -shared -Xcompiler -fPIC -o edge_detect.so edge_detect.cu

canny.so: canny.cu
	nvcc -shared -Xcompiler -fPIC -o canny.so canny.cu

clean:
	rm -f gaussian.so edge_detect.so canny.so

.PHONY: all clean