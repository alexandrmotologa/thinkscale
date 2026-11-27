package config

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// FileConfig models a declarative thinkscale.yaml / thinkscale.json configuration file.
type FileConfig struct {
	Listen        string `json:"listen,omitempty"`
	Upstream      string `json:"upstream,omitempty"`
	APIKey        string `json:"api_key,omitempty"`
	Model         string `json:"model,omitempty"`
	TraceFile     string `json:"trace_file,omitempty"`
	Dataset       string `json:"dataset,omitempty"`
	EnableCockpit *bool  `json:"cockpit,omitempty"`
	Policy        Policy `json:"policy"`
}

// LoadFile loads a JSON or simple YAML configuration file into FileConfig,
// starting from DefaultPolicy() so omitted fields keep calibrated defaults.
func LoadFile(path string) (FileConfig, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return FileConfig{}, fmt.Errorf("read config %s: %w", path, err)
	}
	cfg := FileConfig{
		Policy: DefaultPolicy(),
	}
	ext := strings.ToLower(filepath.Ext(path))
	trimmed := strings.TrimSpace(string(raw))
	if ext == ".json" || strings.HasPrefix(trimmed, "{") {
		if err := json.Unmarshal(raw, &cfg); err != nil {
			return FileConfig{}, fmt.Errorf("parse JSON config %s: %w", path, err)
		}
		if err := cfg.Policy.Validate(); err != nil {
			return FileConfig{}, err
		}
		return cfg, nil
	}

	if err := parseSimpleYAML(trimmed, &cfg); err != nil {
		return FileConfig{}, fmt.Errorf("parse YAML config %s: %w", path, err)
	}
	if err := cfg.Policy.Validate(); err != nil {
		return FileConfig{}, err
	}
	return cfg, nil
}

// parseSimpleYAML parses a clean subset of YAML (top-level keys, nested `policy:` section,
// and `model_pricing:` map) using zero external dependencies.
func parseSimpleYAML(src string, cfg *FileConfig) error {
	lines := strings.Split(src, "\n")
	section := ""
	subSection := ""
	curModel := ""

	for i, line := range lines {
		clean := stripYAMLComment(line)
		if strings.TrimSpace(clean) == "" {
			continue
		}
		indent := len(clean) - len(strings.TrimLeft(clean, " \t"))
		trimmed := strings.TrimSpace(clean)

		colon := strings.IndexByte(trimmed, ':')
		if colon <= 0 {
			return fmt.Errorf("line %d: expected key: value", i+1)
		}
		key := strings.TrimSpace(trimmed[:colon])
		val := strings.TrimSpace(trimmed[colon+1:])
		val = unquoteYAML(val)

		if indent == 0 {
			subSection = ""
			curModel = ""
			if val == "" {
				section = key
				continue
			}
			section = ""
			if err := setTopKey(cfg, key, val); err != nil {
				return fmt.Errorf("line %d: %w", i+1, err)
			}
			continue
		}

		if section == "policy" {
			if indent <= 2 && val == "" {
				subSection = key
				continue
			}
			if subSection == "model_pricing" {
				if indent <= 4 && val == "" {
					curModel = strings.ToLower(key)
					if cfg.Policy.ModelPricing == nil {
						cfg.Policy.ModelPricing = make(map[string]ModelPrice)
					}
					continue
				}
				if curModel != "" {
					mp := cfg.Policy.ModelPricing[curModel]
					fval, err := strconv.ParseFloat(val, 64)
					if err != nil {
						return fmt.Errorf("line %d: invalid float %q", i+1, val)
					}
					switch key {
					case "input_per_1m":
						mp.InputPer1M = fval
					case "output_per_1m":
						mp.OutputPer1M = fval
					}
					cfg.Policy.ModelPricing[curModel] = mp
					continue
				}
			}
			if err := setPolicyKey(&cfg.Policy, key, val); err != nil {
				return fmt.Errorf("line %d: %w", i+1, err)
			}
		}
	}
	return nil
}

func stripYAMLComment(line string) string {
	inSingle := false
	inDouble := false
	for i := 0; i < len(line); i++ {
		switch line[i] {
		case '\'':
			if !inDouble {
				inSingle = !inSingle
			}
		case '"':
			if !inSingle {
				inDouble = !inDouble
			}
		case '#':
			if !inSingle && !inDouble {
				return line[:i]
			}
		}
	}
	return line
}

func unquoteYAML(s string) string {
	if len(s) >= 2 {
		if (s[0] == '"' && s[len(s)-1] == '"') || (s[0] == '\'' && s[len(s)-1] == '\'') {
			return s[1 : len(s)-1]
		}
	}
	return s
}

func setTopKey(cfg *FileConfig, key, val string) error {
	switch key {
	case "listen":
		cfg.Listen = val
	case "upstream":
		cfg.Upstream = val
	case "api_key":
		cfg.APIKey = val
	case "model":
		cfg.Model = val
	case "trace_file":
		cfg.TraceFile = val
	case "dataset":
		cfg.Dataset = val
	case "cockpit":
		b, err := strconv.ParseBool(val)
		if err != nil {
			return err
		}
		cfg.EnableCockpit = &b
	default:
		// Also accept policy keys at top-level for convenience.
		return setPolicyKey(&cfg.Policy, key, val)
	}
	return nil
}

func setPolicyKey(p *Policy, key, val string) error {
	switch key {
	case "min_budget":
		v, err := strconv.Atoi(val)
		if err != nil {
			return err
		}
		p.MinBudget = v
	case "max_budget":
		v, err := strconv.Atoi(val)
		if err != nil {
			return err
		}
		p.MaxBudget = v
	case "gamma":
		v, err := strconv.ParseFloat(val, 64)
		if err != nil {
			return err
		}
		p.Gamma = v
	case "trivial_threshold":
		v, err := strconv.ParseFloat(val, 64)
		if err != nil {
			return err
		}
		p.TrivialThreshold = v
	case "hard_threshold":
		v, err := strconv.ParseFloat(val, 64)
		if err != nil {
			return err
		}
		p.HardThreshold = v
	case "prune_threshold":
		v, err := strconv.ParseFloat(val, 64)
		if err != nil {
			return err
		}
		p.PruneThreshold = v
	case "consensus_quorum":
		v, err := strconv.ParseFloat(val, 64)
		if err != nil {
			return err
		}
		p.ConsensusQuorum = v
	case "rollouts":
		v, err := strconv.Atoi(val)
		if err != nil {
			return err
		}
		p.Rollouts = v
	case "max_depth":
		v, err := strconv.Atoi(val)
		if err != nil {
			return err
		}
		p.MaxDepth = v
	case "strategy":
		p.Strategy = Strategy(strings.ToLower(val))
	case "fork_mode":
		p.ForkMode = ForkMode(strings.ToLower(val))
	case "fast_model":
		p.FastModel = val
	case "enable_budget_cap":
		v, err := strconv.ParseBool(val)
		if err != nil {
			return err
		}
		p.EnableBudgetCap = v
	case "enable_logprob_probe":
		v, err := strconv.ParseBool(val)
		if err != nil {
			return err
		}
		p.EnableLogprobProbe = v
	case "stream_keep_alive":
		v, err := strconv.ParseBool(val)
		if err != nil {
			return err
		}
		p.StreamKeepAlive = v
	case "cache_enabled":
		v, err := strconv.ParseBool(val)
		if err != nil {
			return err
		}
		p.CacheEnabled = v
	case "cache_ttl_seconds":
		v, err := strconv.Atoi(val)
		if err != nil {
			return err
		}
		p.CacheTTLSeconds = v
	case "cache_max_entries":
		v, err := strconv.Atoi(val)
		if err != nil {
			return err
		}
		p.CacheMaxEntries = v
	case "prm_endpoint":
		p.PRMEndpoint = val
	case "input_cost_per_1m":
		v, err := strconv.ParseFloat(val, 64)
		if err != nil {
			return err
		}
		p.InputCostPer1M = v
	case "output_cost_per_1m":
		v, err := strconv.ParseFloat(val, 64)
		if err != nil {
			return err
		}
		p.OutputCostPer1M = v
	}
	return nil
}
