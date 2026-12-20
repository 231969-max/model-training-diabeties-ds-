<?php

declare(strict_types=1);

namespace Diabetes\Tests;

use Diabetes\App;
use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\TestCase;

final class AppTest extends TestCase
{
    private const UI = 'http://localhost:4200';
    private const FULL = ['family_history_diabetes' => 0, 'age' => 45, 'physical_activity_minutes_per_week' => 120,
        'bmi' => 25, 'systolic_bp' => 118, 'glucose_fasting' => 95, 'glucose_postprandial' => 120, 'hba1c' => 5.4];

    private App $app;

    protected function setUp(): void
    {
        $this->app = new App(__DIR__ . '/../models', [self::UI]);
    }

    /** @return array{int, array<string, mixed>} */
    private function post(string $path, mixed $body): array
    {
        $r = $this->app->handle('POST', $path, is_string($body) ? $body : json_encode($body, JSON_THROW_ON_ERROR));
        return [$r->status, json_decode($r->body, true, 512, JSON_THROW_ON_ERROR)];
    }

    public function testHealthReportsLoadedModels(): void
    {
        $r = $this->app->handle('GET', '/api/health');
        self::assertSame(200, $r->status);
        self::assertTrue(json_decode($r->body, true)['models_loaded']);
    }

    public function testHealthFailsWhenModelFilesAreMissing(): void
    {
        $log = ini_set('error_log', '/dev/null');
        $r = (new App(__DIR__ . '/no-such-directory', []))->handle('GET', '/api/health');
        ini_set('error_log', (string) $log);
        self::assertSame(503, $r->status);
        self::assertSame('unhealthy', json_decode($r->body, true)['status']);
    }

    public function testModelsAndDefaults(): void
    {
        $models = json_decode($this->app->handle('GET', '/api/models')->body, true)['models'];
        self::assertSame(['random_forest', 'logistic_regression'], array_keys($models));
        self::assertCount(39, json_decode($this->app->handle('GET', '/api/defaults')->body, true)['defaults']);
    }

    public function testPredictWithBothModels(): void
    {
        $sick = ['age' => 62, 'glucose_fasting' => 155, 'glucose_postprandial' => 230, 'hba1c' => 8.8, 'bmi' => 34.2];
        foreach (['random_forest', 'logistic_regression'] as $model) {
            [$status, $r] = $this->post('/api/predict', $sick + ['model_choice' => $model]);
            self::assertSame(200, $status);
            self::assertSame($model, $r['model_key']);
            self::assertSame(1, $r['prediction']);
            self::assertEqualsWithDelta(100, $r['probability_diabetic'] + $r['probability_non_diabetic'], 0.011);
            self::assertNotSame($r['model_name'], $r['shadow_model']['name']);
        }
    }

    #[DataProvider('badPredictions')]
    public function testPredictRejectsBadInput(string $body): void
    {
        [$status, $r] = $this->post('/api/predict', $body);
        self::assertSame(400, $status);
        self::assertFalse($r['success']);
    }

    /** @return list<array{string}> */
    public static function badPredictions(): array
    {
        return [['not json'], ['[1]'], ['{"age": "abc"}'], ['{"age": null}'], ['{"bmi": [1]}'], ['{"bmi": "1e999"}'],
            ['{"gender": "<b>"}'], ['{"model_choice": "other"}'], ['{"model_choice": []}']];
    }

    public function testCompleteRecordsAreDecided(): void
    {
        [, $low] = $this->post('/api/triage', ['age' => 22, 'hba1c' => 4.6] + self::FULL);
        self::assertSame('low_risk', $low['decision']);
        self::assertStringContainsString('does not rule out', $low['caution']);

        [, $high] = $this->post('/api/triage', ['hba1c' => 8.5, 'glucose_fasting' => 160, 'glucose_postprandial' => 230] + self::FULL);
        self::assertSame('high_risk', $high['decision']);
        self::assertNull($high['next_best_test']);
        self::assertNull($high['caution']);
    }

    public function testMissingLabsDeferAndRecommendAMissingLab(): void
    {
        [, $r] = $this->post('/api/triage', ['age' => 52, 'bmi' => 29, 'glucose_fasting' => 110]);
        self::assertSame('defer', $r['decision']);
        self::assertSame('hba1c', $r['next_best_test']['test']);
        self::assertEqualsCanonicalizing(['hba1c', 'glucose_postprandial'], array_keys($r['next_best_test']['alternatives']));
    }

    public function testBlankStringsCountAsMissing(): void
    {
        [$status, $r] = $this->post('/api/triage', ['hba1c' => '', 'glucose_postprandial' => null, 'alpha' => '0.10'] + self::FULL);
        self::assertSame(200, $status);
        self::assertSame(['glucose_postprandial', 'hba1c'], $r['missing_features']);
    }

    /** Each interval must say what the engine really decides once that value is entered. */
    public function testDecisionIntervalsAgreeWithResubmittingTheRecord(): void
    {
        $record = ['glucose_fasting' => 112] + self::FULL;
        unset($record['hba1c'], $record['glucose_postprandial']);
        $intervals = $this->post('/api/triage', $record)[1]['next_best_test']['decision_intervals'];
        self::assertGreaterThan(1, count($intervals));
        foreach ($intervals as $interval) {
            foreach (['from', 'to'] as $end) {
                $again = $this->post('/api/triage', ['hba1c' => $interval[$end]] + $record)[1];
                self::assertSame($interval['decision'], $again['decision']);
            }
        }
    }

    #[DataProvider('badTriage')]
    public function testTriageRejectsBadInput(string $body): void
    {
        [$status, $r] = $this->post('/api/triage', $body);
        self::assertSame(400, $status);
        self::assertFalse($r['success']);
    }

    /** @return list<array{string}> */
    public static function badTriage(): array
    {
        return [['{}'], ['[1]'], ['{"age": "abc"}'], ['{"hba1c": 99}'], ['{"age": "nan"}'], ['{"age": [40]}'],
            ['{"age": 40, "alpha": 0.3}'], ['{"age": 40, "alpha": null}'], ['{"family_history_diabetes": 0.5}']];
    }

    public function testCorsAllowsOnlyConfiguredOrigins(): void
    {
        $ok = $this->app->handle('OPTIONS', '/api/predict', '', self::UI);
        self::assertSame(204, $ok->status);
        self::assertSame(self::UI, $ok->headers['Access-Control-Allow-Origin']);
        $other = $this->app->handle('OPTIONS', '/api/predict', '', 'https://example.org');
        self::assertArrayNotHasKey('Access-Control-Allow-Origin', $other->headers);
    }

    public function testRouting(): void
    {
        self::assertSame(404, $this->app->handle('GET', '/nope')->status);
        $r = $this->app->handle('GET', '/api/predict');
        self::assertSame(405, $r->status);
        self::assertSame('POST, OPTIONS', $r->headers['Allow']);
    }

    public function testTriagePageRenders(): void
    {
        $r = $this->app->handle('GET', '/triage');
        self::assertSame(200, $r->status);
        self::assertStringContainsString('name="hba1c" type="number" step="any" min="4" max="9.8"', $r->body);
    }
}
