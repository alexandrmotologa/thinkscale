.PHONY: build test bench lint run-sim clean

BINARY := thinkscale
ifeq ($(OS),Windows_NT)
	BINARY := thinkscale.exe
endif

build:
	go build -ldflags="-s -w" -o $(BINARY) ./cmd/thinkscale

test:
	go test -race -v ./...

bench:
	go test -bench=. -benchmem ./pkg/... ./test/...

vet:
	go vet ./...

clean:
	rm -f thinkscale thinkscale.exe coverage.out coverage.html
