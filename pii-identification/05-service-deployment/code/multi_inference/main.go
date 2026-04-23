package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/signal"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

// Backend represents a gpu server instance
type Backend struct {
	URL                 string
	Healthy             bool
	ActiveConns         int64
	ConsecutiveFailures int           // Circuit Breaker: 연속 실패 횟수
	CircuitOpenUntil    time.Time     // Circuit Breaker: 차단 해제 시간
	mu                  sync.RWMutex
}

// LoadBalancer manages multiple backends
type LoadBalancer struct {
	backends       []*Backend
	currentIdx     uint64
	maxConnsPerBackend int
	client         *http.Client
	requestQueue   chan *queuedRequest
	queueSize      int
	stats          *Stats
}

// Stats tracks request statistics
type Stats struct {
	TotalRequests   int64
	SuccessRequests int64
	FailedRequests  int64
	QueuedRequests  int64
	mu              sync.RWMutex
}

type queuedRequest struct {
	w          http.ResponseWriter
	r          *http.Request
	done       chan struct{}
	body       []byte
}

// Config holds the configuration
type Config struct {
	ListenPort         int      `json:"listen_port"`
	BackendURLs        []string `json:"backend_urls"`
	MaxConnsPerBackend int      `json:"max_conns_per_backend"`
	QueueSize          int      `json:"queue_size"`
	HealthCheckInterval int     `json:"health_check_interval_seconds"`
	RequestTimeout     int      `json:"request_timeout_seconds"`
}

func NewLoadBalancer(config *Config) *LoadBalancer {
	backends := make([]*Backend, len(config.BackendURLs))
	for i, url := range config.BackendURLs {
		backends[i] = &Backend{
			URL:     url,
			Healthy: true,
		}
	}

	lb := &LoadBalancer{
		backends:           backends,
		maxConnsPerBackend: config.MaxConnsPerBackend,
		client: &http.Client{
			Timeout: time.Duration(config.RequestTimeout) * time.Second,
		},
		requestQueue: make(chan *queuedRequest, config.QueueSize),
		queueSize:    config.QueueSize,
		stats:        &Stats{},
	}

	return lb
}

// getNextBackend returns the next available backend using round-robin
func (lb *LoadBalancer) getNextBackend() *Backend {
	attempts := len(lb.backends)
	for i := 0; i < attempts; i++ {
		idx := atomic.AddUint64(&lb.currentIdx, 1) % uint64(len(lb.backends))
		backend := lb.backends[idx]
		
		backend.mu.RLock()
		healthy := backend.Healthy
		conns := backend.ActiveConns
		backend.mu.RUnlock()

		if healthy && conns < int64(lb.maxConnsPerBackend) {
			return backend
		}
	}
	return nil
}

// getLeastConnBackend returns the backend with least connections
// Circuit Breaker: 차단된 백엔드는 제외
func (lb *LoadBalancer) getLeastConnBackend() *Backend {
	return lb.getLeastConnBackendExcluding(nil)
}

// getLeastConnBackendExcluding returns the backend with least connections, excluding specified backend
func (lb *LoadBalancer) getLeastConnBackendExcluding(exclude *Backend) *Backend {
	var selected *Backend
	var minConns int64 = int64(lb.maxConnsPerBackend + 1)
	now := time.Now()

	for _, backend := range lb.backends {
		if backend == exclude {
			continue
		}

		backend.mu.RLock()
		healthy := backend.Healthy
		conns := backend.ActiveConns
		circuitOpen := backend.CircuitOpenUntil.After(now)
		backend.mu.RUnlock()

		// Circuit Breaker: 차단 중이면 건너뜀
		if circuitOpen {
			continue
		}

		if healthy && conns < minConns && conns < int64(lb.maxConnsPerBackend) {
			selected = backend
			minConns = conns
		}
	}
	return selected
}

// Circuit Breaker 설정값
const (
	circuitBreakerThreshold = 3              // 연속 실패 횟수 임계값
	circuitBreakerTimeout   = 30 * time.Second // 차단 시간
	maxRetries              = 2              // 최대 재시도 횟수
)

// proxyRequestWithRetry forwards the request to a backend with retry logic
// firstBackend: round-robin으로 이미 선택된 첫 번째 백엔드
func (lb *LoadBalancer) proxyRequestWithRetry(w http.ResponseWriter, r *http.Request, body []byte, firstBackend *Backend) {
	// 첫 시도: 전달받은 round-robin 백엔드 사용
	success := lb.proxyRequest(w, r, body, firstBackend)
	if success {
		return
	}
	log.Printf("[WARN] Retry: Backend %s failed, trying another...", firstBackend.URL)

	// 재시도: round-robin으로 다른 백엔드 선택
	for attempt := 1; attempt <= maxRetries; attempt++ {
		backend := lb.getNextBackend()
		if backend == nil {
			break
		}
		success := lb.proxyRequest(w, r, body, backend)
		if success {
			return
		}
		log.Printf("[WARN] Retry %d: Backend %s failed, trying another...", attempt, backend.URL)
	}

	// 모든 재시도 실패
	http.Error(w, "All backends failed", http.StatusServiceUnavailable)
	atomic.AddInt64(&lb.stats.FailedRequests, 1)
}

// proxyRequest forwards the request to a backend
// Returns true on success, false on failure (for retry logic)
func (lb *LoadBalancer) proxyRequest(w http.ResponseWriter, r *http.Request, body []byte, backend *Backend) bool {
	atomic.AddInt64(&backend.ActiveConns, 1)
	defer atomic.AddInt64(&backend.ActiveConns, -1)

	// Create new request to backend
	targetURL := backend.URL + r.URL.Path
	if r.URL.RawQuery != "" {
		targetURL += "?" + r.URL.RawQuery
	}

	proxyReq, err := http.NewRequest(r.Method, targetURL, bytes.NewReader(body))
	if err != nil {
		log.Printf("[ERROR] Failed to create proxy request: %v", err)
		return false
	}

	// Copy headers
	for key, values := range r.Header {
		for _, value := range values {
			proxyReq.Header.Add(key, value)
		}
	}

	// Send request to backend
	startTime := time.Now()
	resp, err := lb.client.Do(proxyReq)
	duration := time.Since(startTime)

	if err != nil {
		log.Printf("[ERROR] Backend %s failed: %v (took %v)", backend.URL, err, duration)
		lb.markBackendFailed(backend)
		return false
	}
	defer resp.Body.Close()

	// 성공 시 Circuit Breaker 카운터 리셋
	lb.markBackendSuccess(backend)

	// Copy response headers
	for key, values := range resp.Header {
		for _, value := range values {
			w.Header().Add(key, value)
		}
	}

	// Copy response body
	w.WriteHeader(resp.StatusCode)
	io.Copy(w, resp.Body)

	atomic.AddInt64(&lb.stats.SuccessRequests, 1)
	log.Printf("[INFO] %s %s -> %s (%d) took %v", r.Method, r.URL.Path, backend.URL, resp.StatusCode, duration)
	return true
}

// markBackendFailed updates backend state on failure (Circuit Breaker)
func (lb *LoadBalancer) markBackendFailed(backend *Backend) {
	backend.mu.Lock()
	defer backend.mu.Unlock()
	
	backend.ConsecutiveFailures++
	backend.Healthy = false
	
	if backend.ConsecutiveFailures >= circuitBreakerThreshold {
		backend.CircuitOpenUntil = time.Now().Add(circuitBreakerTimeout)
		log.Printf("[CIRCUIT BREAKER] Backend %s is now OPEN (blocked for %v)", backend.URL, circuitBreakerTimeout)
	}
}

// markBackendSuccess resets backend failure counter on success
func (lb *LoadBalancer) markBackendSuccess(backend *Backend) {
	backend.mu.Lock()
	defer backend.mu.Unlock()
	
	if backend.ConsecutiveFailures > 0 {
		backend.ConsecutiveFailures = 0
		log.Printf("[CIRCUIT BREAKER] Backend %s failure counter reset", backend.URL)
	}
	backend.Healthy = true
}

// handleRequest handles incoming requests
func (lb *LoadBalancer) handleRequest(w http.ResponseWriter, r *http.Request) {
	atomic.AddInt64(&lb.stats.TotalRequests, 1)

	// Read body once
	body, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, "Failed to read request body", http.StatusBadRequest)
		return
	}
	r.Body.Close()

	// Try to get an available backend using round-robin
	backend := lb.getNextBackend()
	if backend != nil {
		lb.proxyRequestWithRetry(w, r, body, backend)
		return
	}

	// All backends busy, queue the request
	atomic.AddInt64(&lb.stats.QueuedRequests, 1)
	currentQueueLen := len(lb.requestQueue)
	log.Printf("[WARN] All backends busy, queuing request... (queue: %d/%d)", currentQueueLen+1, lb.queueSize)

	// 큐가 150개 이상이면 경고 로그
	if currentQueueLen >= 150 {
		log.Printf("[WARN] Queue length %d exceeded threshold 150 (capacity: %d)", currentQueueLen+1, lb.queueSize)
	}

	queued := &queuedRequest{
		w:    w,
		r:    r,
		body: body,
		done: make(chan struct{}),
	}

	select {
	case lb.requestQueue <- queued:
		// Wait for request to complete
		<-queued.done
	default:
		// Queue full (200개)
		http.Error(w, "Service overloaded, please retry later", http.StatusServiceUnavailable)
		atomic.AddInt64(&lb.stats.FailedRequests, 1)
		log.Printf("[ERROR] Queue is FULL (%d/%d), rejecting request", lb.queueSize, lb.queueSize)
	}
}

// processQueue processes queued requests
func (lb *LoadBalancer) processQueue(ctx context.Context) {
	for {
		select {
		case <-ctx.Done():
			return
		case queued := <-lb.requestQueue:
			// Wait for an available backend (round-robin)
			for {
				backend := lb.getNextBackend()
				if backend != nil {
					lb.proxyRequestWithRetry(queued.w, queued.r, queued.body, backend)
					close(queued.done)
					break
				}
				time.Sleep(100 * time.Millisecond)
			}
		}
	}
}

// healthCheck periodically checks backend health
func (lb *LoadBalancer) healthCheck(ctx context.Context, interval time.Duration) {
	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			for _, backend := range lb.backends {
				go func(b *Backend) {
					resp, err := lb.client.Get(b.URL + "/health")
					if err != nil || resp.StatusCode != http.StatusOK {
						b.mu.Lock()
						if b.Healthy {
							if err != nil {
								log.Printf("[WARN] Backend %s is unhealthy: %v", b.URL, err)
							} else {
								log.Printf("[WARN] Backend %s is unhealthy: status code %d", b.URL, resp.StatusCode)
							}
						}
						b.Healthy = false
						b.mu.Unlock()
						if err == nil {
							resp.Body.Close()
						}
						return
					}
					resp.Body.Close()

					b.mu.Lock()
					if !b.Healthy {
						log.Printf("[INFO] Backend %s is now healthy", b.URL)
					}
					b.Healthy = true
					b.mu.Unlock()
				}(backend)
			}
		}
	}
}

// handleStats returns current statistics
func (lb *LoadBalancer) handleStats(w http.ResponseWriter, r *http.Request) {
	now := time.Now()
	stats := map[string]interface{}{
		"total_requests":   atomic.LoadInt64(&lb.stats.TotalRequests),
		"success_requests": atomic.LoadInt64(&lb.stats.SuccessRequests),
		"failed_requests":  atomic.LoadInt64(&lb.stats.FailedRequests),
		"queued_requests":  atomic.LoadInt64(&lb.stats.QueuedRequests),
		"queue_size":       len(lb.requestQueue),
		"queue_capacity":   lb.queueSize,
		"backends":         []map[string]interface{}{},
	}

	backends := []map[string]interface{}{}
	for _, b := range lb.backends {
		b.mu.RLock()
		circuitOpen := b.CircuitOpenUntil.After(now)
		circuitOpenSecs := 0
		if circuitOpen {
			circuitOpenSecs = int(b.CircuitOpenUntil.Sub(now).Seconds())
		}
		backends = append(backends, map[string]interface{}{
			"url":                  b.URL,
			"healthy":              b.Healthy,
			"active_conns":         b.ActiveConns,
			"consecutive_failures": b.ConsecutiveFailures,
			"circuit_open":         circuitOpen,
			"circuit_open_secs":    circuitOpenSecs,
		})
		b.mu.RUnlock()
	}
	stats["backends"] = backends

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(stats)
}

func loadConfig(path string) (*Config, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	config := &Config{}
	decoder := json.NewDecoder(file)
	if err := decoder.Decode(config); err != nil {
		return nil, err
	}
	return config, nil
}

func main() {
	configPath := flag.String("config", "config.json", "Path to config file")
	flag.Parse()

	// Load configuration
	config, err := loadConfig(*configPath)
	if err != nil {
		log.Printf("Failed to load config from %s, using defaults: %v", *configPath, err)
		config = &Config{
			ListenPort:         18005,
			BackendURLs:        []string{
				"http://127.0.0.1:58581",
				"http://127.0.0.1:58582",
				"http://127.0.0.1:58583",
				"http://127.0.0.1:58584",
				"http://127.0.0.1:58585",
				"http://127.0.0.1:58586",
			},
			MaxConnsPerBackend: 2,
			QueueSize:          200,
			HealthCheckInterval: 5,  // 30초 -> 5초로 단축
			RequestTimeout:     300,
		}
	}

	lb := NewLoadBalancer(config)

	// Context for graceful shutdown
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	// Start queue processor
	go lb.processQueue(ctx)

	// Start health checker
	go lb.healthCheck(ctx, time.Duration(config.HealthCheckInterval)*time.Second)

	// HTTP handlers
	mux := http.NewServeMux()
	mux.HandleFunc("/lb/stats", lb.handleStats)
	mux.HandleFunc("/", lb.handleRequest)

	server := &http.Server{
		Addr:    fmt.Sprintf(":%d", config.ListenPort),
		Handler: mux,
	}

	// Graceful shutdown
	go func() {
		sigChan := make(chan os.Signal, 1)
		signal.Notify(sigChan, syscall.SIGINT, syscall.SIGTERM)
		<-sigChan

		log.Println("[INFO] Shutting down gracefully...")
		cancel()

		shutdownCtx, shutdownCancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer shutdownCancel()
		server.Shutdown(shutdownCtx)
	}()

	log.Printf("[INFO] Load Balancer started on port %d", config.ListenPort)
	log.Printf("[INFO] Backends: %v", config.BackendURLs)
	log.Printf("[INFO] Max connections per backend: %d", config.MaxConnsPerBackend)
	log.Printf("[INFO] Queue size: %d", config.QueueSize)

	if err := server.ListenAndServe(); err != http.ErrServerClosed {
		log.Fatalf("Server error: %v", err)
	}
}
