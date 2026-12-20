<?php

declare(strict_types=1);

namespace Diabetes;

/**
 * Missingness-conditional conformal triage of one, possibly incomplete, record.
 *
 * PHP port of TriageEngine in triage_core.py, the module used by the experiments. The robust
 * TabTransformer has a single categorical token, so its encoder is an exact three-row table.
 * tests/ParityTest.php checks that both implementations return the same results.
 */
final class TriageEngine
{
    /** Grid step used when scanning a missing lab for decision intervals (lab units). */
    private const LAB_STEP = ['hba1c' => 0.05, 'glucose_fasting' => 1.0, 'glucose_postprandial' => 1.0];

    /** @var array<string, array{float, float}> */
    public readonly array $ranges;
    public readonly string $note;
    /** @var list<string> */
    public readonly array $featureOrder;
    /** @var array<string, mixed> */
    private readonly array $a;

    public function __construct(string $artifact)
    {
        $this->a = Files::json($artifact);
        $this->ranges = $this->a['valid_ranges'];
        $this->note = $this->a['meta']['note'];
        $this->featureOrder = [$this->a['cat_col'], ...$this->a['num_cols']];
    }

    /**
     * @param array<string, mixed> $record any subset of the inputs; blank or absent means missing
     * @return array<string, mixed>
     */
    public function triage(array $record, float $alpha = 0.10): array
    {
        $level = number_format($alpha, 2, '.', '');
        if (!isset($this->a['thresholds'][$level])) {
            throw new InvalidInput('alpha must be one of ' . implode(', ', array_keys($this->a['thresholds'])));
        }
        $values = $this->parse($record);
        $missing = array_map(is_null(...), $values);
        if (!in_array(false, $missing, true)) {
            throw new InvalidInput('At least one measurement is required');
        }

        $logit = $this->logit($values);
        $pattern = self::patternKey($missing);
        $labels = $this->predictionSet($logit, $level, $pattern);
        $decision = self::decision($labels);

        $nextTest = null;
        $options = $this->a['resolution'][$level][$pattern] ?? [];
        if ($decision === 'defer' && $options !== []) {
            $best = array_search(max($options), $options, true);
            $nextTest = [
                'test' => $best,
                'expected_resolution_rate' => $options[$best],
                'alternatives' => $options,
                'decision_intervals' => $this->decisionIntervals($values, $best, $level),
            ];
        }
        return [
            'probability_diabetic' => 1.0 / (1.0 + exp(-$logit / $this->a['temperature'])),
            'prediction_set' => $labels,
            'decision' => $decision,
            'alpha' => $alpha,
            'target_coverage' => round(1.0 - $alpha, 4),
            'missing_features' => array_keys(array_filter($missing)),
            'next_best_test' => $nextTest,
        ];
    }

    /**
     * Which result of the missing lab would give which decision, other inputs as entered.
     *
     * @param array<string, ?float> $values
     * @return list<array{decision: string, from: float, to: float}>
     */
    private function decisionIntervals(array $values, string $lab, string $level): array
    {
        [$lo, $hi] = $this->ranges[$lab];
        $step = self::LAB_STEP[$lab];
        $start = ceil($lo / $step) * $step;
        $count = (int) ceil(($hi + $step / 2 - $start) / $step);

        $runs = [];
        for ($i = 0; $i < $count; $i++) {
            $values[$lab] = round($start + $i * $step, 4);
            $pattern ??= self::patternKey(array_map(is_null(...), $values));
            $decision = self::decision($this->predictionSet($this->logit($values), $level, $pattern));
            $last = array_key_last($runs);
            if ($last !== null && $runs[$last]['decision'] === $decision) {
                $runs[$last]['to'] = $values[$lab];
            } else {
                $runs[] = ['decision' => $decision, 'from' => $values[$lab], 'to' => $values[$lab]];
            }
        }
        return $runs;
    }

    /** @param array<string, ?float> $values */
    private function logit(array $values): float
    {
        $family = $values[$this->a['cat_col']];
        $h = $this->a['cat_table'][$family === null ? 2 : (int) $family];
        $flags = [];
        foreach ($this->a['num_cols'] as $j => $col) {
            $h[] = (($values[$col] ?? $this->a['num_medians'][$j]) - $this->a['scaler_mean'][$j])
                / $this->a['scaler_scale'][$j];
            $flags[] = $values[$col] === null ? 1.0 : 0.0;
        }
        $h = [...$h, ...$flags];

        $lastLayer = array_key_last($this->a['mlp']);
        foreach ($this->a['mlp'] as $k => [$weights, $bias]) {
            $out = [];
            foreach ($weights as $r => $row) {
                $sum = $bias[$r];
                foreach ($row as $c => $w) {
                    $sum += $w * $h[$c];
                }
                $out[] = $k === $lastLayer ? $sum : max($sum, 0.0);
            }
            $h = $out;
        }
        return $h[0];
    }

    /** @return list<string> labels kept in the conformal set */
    private function predictionSet(float $logit, string $level, string $pattern): array
    {
        [$t0, $t1] = $this->a['thresholds'][$level][$pattern];
        return [...($logit <= $t0 ? ['non_diabetic'] : []), ...($logit >= $t1 ? ['diabetic'] : [])];
    }

    /** @param list<string> $labels */
    private static function decision(array $labels): string
    {
        return match ($labels) {
            ['non_diabetic'] => 'low_risk',
            ['diabetic'] => 'high_risk',
            default => 'defer',
        };
    }

    /** @param array<string, bool> $missing */
    private static function patternKey(array $missing): string
    {
        return implode('', array_map(intval(...), $missing));
    }

    /**
     * @param array<string, mixed> $record
     * @return array<string, ?float> in feature order
     */
    private function parse(array $record): array
    {
        $out = [];
        foreach ($this->featureOrder as $col) {
            $raw = $record[$col] ?? null;
            if ($raw === null || (is_string($raw) && trim($raw) === '')) {
                $out[$col] = null;
                continue;
            }
            if (!is_bool($raw) && !is_numeric($raw)) {
                throw new InvalidInput("$col must be a number or left blank");
            }
            $value = (float) $raw;
            $binary = $col === $this->a['cat_col'];
            [$lo, $hi] = $binary ? [0, 1] : $this->ranges[$col];
            if ($value < $lo || $value > $hi || ($binary && $value !== 0.0 && $value !== 1.0)) {
                throw new InvalidInput("$col must be between $lo and $hi, or left blank");
            }
            $out[$col] = $value;
        }
        return $out;
    }
}
