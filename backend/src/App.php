<?php

declare(strict_types=1);

namespace Diabetes;

/** Routes a request to the prediction or triage service and adds CORS headers. */
final class App
{
    private const ROUTES = [
        '/' => ['GET', 'index'],
        '/api/health' => ['GET', 'health'],
        '/api/models' => ['GET', 'models'],
        '/api/defaults' => ['GET', 'defaults'],
        '/api/predict' => ['POST', 'predict'],
        '/api/triage' => ['POST', 'triage'],
        '/triage' => ['GET', 'triagePage'],
    ];

    // Test-set negative predictive value of sequential low-risk calls was 0.81 (conformal_sequential.csv).
    private const LOW_RISK_CAUTION =
        'About 1 in 5 low-risk results were wrong in testing. This does not rule out diabetes.';

    /** @param list<string> $allowedOrigins Origins allowed by CORS; "*" allows any. */
    public function __construct(private readonly string $modelDir, private readonly array $allowedOrigins)
    {
    }

    public function handle(string $method, string $path, string $body = '', ?string $origin = null): Response
    {
        $response = $this->dispatch($method, $path, $body);
        $response->headers += $this->corsHeaders($origin) + ['X-Content-Type-Options' => 'nosniff'];
        return $response;
    }

    private function dispatch(string $method, string $path, string $body): Response
    {
        [$allowed, $action] = self::ROUTES[$path] ?? [null, null];
        if ($action === null) {
            return Response::json(['success' => false, 'error' => 'Not found'], 404);
        }
        if ($method === 'OPTIONS') {
            return new Response(204);
        }
        if ($method !== $allowed && !($method === 'HEAD' && $allowed === 'GET')) {
            $response = Response::json(['success' => false, 'error' => "Use $allowed"], 405);
            $response->headers['Allow'] = "$allowed, OPTIONS";
            return $response;
        }
        try {
            return $this->$action($body);
        } catch (InvalidInput $e) {
            return Response::json(['success' => false, 'error' => $e->getMessage()], 400);
        } catch (\Throwable $e) {
            error_log((string) $e);
            return Response::json(['success' => false, 'error' => 'Internal server error'], 500);
        }
    }

    /** @return array<string, string> */
    private function corsHeaders(?string $origin): array
    {
        $any = in_array('*', $this->allowedOrigins, true);
        if (!$any && ($origin === null || !in_array($origin, $this->allowedOrigins, true))) {
            return ['Vary' => 'Origin'];
        }
        return [
            'Access-Control-Allow-Origin' => $any ? '*' : $origin,
            'Access-Control-Allow-Methods' => 'GET, POST, OPTIONS',
            'Access-Control-Allow-Headers' => 'Content-Type, Accept',
            'Vary' => 'Origin',
        ];
    }

    private function index(): Response
    {
        return Response::json([
            'service' => 'Diabetes Prediction Clinical API',
            'runtime' => 'PHP ' . PHP_VERSION,
            'endpoints' => array_keys(self::ROUTES),
        ]);
    }

    /** Loads every model, so "healthy" means that predictions can really be served. */
    private function health(): Response
    {
        try {
            new Predictor($this->modelDir);
            $this->triageEngine();
            $loaded = true;
        } catch (\Throwable $e) {
            error_log((string) $e);
            $loaded = false;
        }
        return Response::json([
            'status' => $loaded ? 'healthy' : 'unhealthy',
            'service' => 'Diabetes Prediction Clinical API',
            'runtime' => 'PHP ' . PHP_VERSION,
            'models_loaded' => $loaded,
            'models_available' => array_keys(Schema::MODEL_SPECS),
            'default_model' => Schema::DEFAULT_MODEL,
        ], $loaded ? 200 : 503);
    }

    private function models(): Response
    {
        return Response::json(['models' => Schema::MODEL_SPECS]);
    }

    private function defaults(): Response
    {
        return Response::json(['defaults' => Schema::DEFAULTS, 'options' => Schema::OPTIONS]);
    }

    private function predict(string $body): Response
    {
        $data = self::jsonObject($body);
        $key = $data['model_choice'] ?? Schema::DEFAULT_MODEL;
        if (!is_string($key) || !isset(Schema::MODEL_SPECS[$key])) {
            throw new InvalidInput('model_choice must be one of: ' . implode(', ', array_keys(Schema::MODEL_SPECS)));
        }
        $shadowKey = $key === 'random_forest' ? 'logistic_regression' : 'random_forest';

        $record = Schema::completeRecord($data);
        $predictor = new Predictor($this->modelDir);
        $p = $predictor->probability($key, $record);
        $shadow = $predictor->probability($shadowKey, $record);
        $spec = Schema::MODEL_SPECS[$key];
        $diabetic = $p > 0.5;

        return Response::json([
            'success' => true,
            'model_key' => $key,
            'model_name' => $spec['name'],
            'model_badge' => $spec['badge'],
            'prediction' => (int) $diabetic,
            'label' => $diabetic ? 'Diabetic (Class 1)' : 'Healthy / Non-Diabetic (Class 0)',
            'probability_non_diabetic' => round(100 * (1 - $p), 2),
            'probability_diabetic' => round(100 * $p, 2),
            'confidence' => round(100 * max($p, 1 - $p), 2),
            'status_message' => $diabetic
                ? 'Diabetes risk detected (Class 1).' : 'Diabetes risk not detected (Class 0).',
            'status_level' => $diabetic ? 'danger' : 'success',
            'shadow_model' => [
                'name' => Schema::MODEL_SPECS[$shadowKey]['name'],
                'prediction' => (int) ($shadow > 0.5),
                'probability_diabetic' => round(100 * $shadow, 2),
            ],
            'model_metrics' => $spec,
        ]);
    }

    private function triage(string $body): Response
    {
        $data = self::jsonObject($body);
        $alpha = array_key_exists('alpha', $data) ? $data['alpha'] : 0.10;
        if (!is_numeric($alpha)) {
            throw new InvalidInput('alpha must be a number');
        }
        $engine = $this->triageEngine();
        $result = $engine->triage($data, (float) $alpha);
        return Response::json([
            'success' => true,
            ...$result,
            'caution' => $result['decision'] === 'low_risk' ? self::LOW_RISK_CAUTION : null,
            'note' => $engine->note,
        ]);
    }

    private function triagePage(): Response
    {
        $ranges = $this->triageEngine()->ranges;
        ob_start();
        require __DIR__ . '/../templates/triage.php';
        return new Response(200, (string) ob_get_clean(), ['Content-Type' => 'text/html; charset=utf-8']);
    }

    private function triageEngine(): TriageEngine
    {
        return new TriageEngine($this->modelDir . '/triage_artifact.json');
    }

    /** @return array<string, mixed> */
    private static function jsonObject(string $body): array
    {
        $data = json_decode($body);
        if (!$data instanceof \stdClass) {
            throw new InvalidInput('Send a JSON object');
        }
        return (array) $data;
    }
}
