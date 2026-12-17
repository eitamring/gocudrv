//go:build cuda_integration

package cuda_test

import (
	"bytes"
	"context"
	"os"
	"testing"

	"github.com/eitamring/gocudrv/cuda"
)

func TestFluxPTX(t *testing.T) {
	// Read the checked-in GoSketch-arc PTX from its checkout.
	path := os.Getenv("FLUX_MATERIALMASK_PTX")
	if path == "" {
		path = `C:\Users\eitam\projects\build-assistant\inputs\eitamlabs\GoSketch-arc\internal\ptxassets\assets\materialmask.ptx`
	}
	ptx, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("Read materialmask PTX (set FLUX_MATERIALMASK_PTX to its path): %v", err)
	}

	if err := cuda.Init(); err != nil {
		t.Fatalf("Init: %v", err)
	}
	dev, err := cuda.GetDevice(0)
	if err != nil {
		t.Fatalf("GetDevice: %v", err)
	}
	name, err := dev.Name()
	if err != nil {
		t.Fatalf("Device.Name: %v", err)
	}
	t.Logf("CUDA device: %s", name)

	cleanup := func(name string, close func() error) {
		t.Cleanup(func() {
			if err := close(); err != nil {
				t.Errorf("Close %s: %v", name, err)
			}
		})
	}
	ctx, err := dev.Primary()
	if err != nil {
		t.Fatalf("Primary: %v", err)
	}
	cleanup("context", ctx.Close)
	mod, err := ctx.LoadModule(ptx)
	if err != nil {
		t.Fatalf("LoadModule %q: %v", path, err)
	}
	cleanup("materialmask module", mod.Close)
	fn, err := mod.Function("materialCues")
	if err != nil {
		t.Fatalf("Resolve materialCues: %v", err)
	}

	const width, height = 2, 2
	rgba := []byte{
		0, 0, 0, 255, 255, 0, 0, 255, // Black background and opaque red.
		0, 255, 0, 255, 255, 0, 0, 128, // Opaque green and half-alpha red.
	}
	bg := context.Background()
	upload := func(name string, data []byte) *cuda.Buffer[byte] {
		buf, err := cuda.Alloc[byte](ctx, len(data))
		if err != nil {
			t.Fatalf("Alloc %s: %v", name, err)
		}
		cleanup(name, buf.Close)
		if err := buf.CopyFrom(bg, data); err != nil {
			t.Fatalf("CopyFrom %s: %v", name, err)
		}
		return buf
	}
	src := upload("RGBA", rgba)
	sentinel := []byte{17, 17, 17, 17}
	foreground := upload("foreground", sentinel)
	color := upload("color", sentinel)
	evidence := upload("evidence", sentinel)

	cfg := cuda.LaunchConfig{GridX: 1, GridY: 1, GridZ: 1, BlockX: 8, BlockY: 8, BlockZ: 1}
	if err := fn.Launch(bg, cfg,
		cuda.Arg(src), cuda.ArgValue[int32](width*4),
		cuda.Arg(foreground), cuda.ArgValue[int32](width),
		cuda.Arg(color), cuda.ArgValue[int32](width),
		cuda.Arg(evidence), cuda.ArgValue[int32](width),
		cuda.ArgValue[float32](0), cuda.ArgValue[float32](0), cuda.ArgValue[float32](0), // Black background.
		cuda.ArgValue[float32](0),                                // Red material hue.
		cuda.ArgValue[float32](0.1), cuda.ArgValue[float32](0.2), // Background distance.
		cuda.ArgValue[float32](0.02), cuda.ArgValue[float32](0.08), // Hue distance.
		cuda.ArgValue[float32](0.1), cuda.ArgValue[float32](0.2), // Saturation.
		cuda.ArgValue[int32](0), cuda.ArgValue[int32](0), // ROI origin.
		cuda.ArgValue[int32](width), cuda.ArgValue[int32](height), // ROI size.
	); err != nil {
		t.Fatalf("Launch materialCues: %v", err)
	}
	if err := ctx.Synchronize(bg); err != nil {
		t.Fatalf("Synchronize materialCues: %v", err)
	}

	for _, plane := range []struct {
		name string
		buf  *cuda.Buffer[byte]
		want []byte
	}{
		{"foreground", foreground, []byte{0, 255, 255, 128}},
		{"color", color, []byte{0, 255, 0, 255}},
		{"evidence", evidence, []byte{0, 255, 0, 128}},
	} {
		got := make([]byte, width*height)
		if err := plane.buf.CopyTo(bg, got); err != nil {
			t.Fatalf("CopyTo %s: %v", plane.name, err)
		}
		if !bytes.Equal(got, plane.want) {
			t.Errorf("materialCues %s = %v, want %v", plane.name, got, plane.want)
			continue
		}
		t.Logf("materialCues %s = %v", plane.name, got)
	}
}
