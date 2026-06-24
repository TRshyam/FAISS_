document.addEventListener('DOMContentLoaded', () => {
    // --- UI Elements ---
    const currentTimeEl = document.getElementById('current-time');
    const hudFpsEl = document.getElementById('hud-fps');
    
    // Stats Elements
    const statTotalVisitorsEl = document.getElementById('stat-total-visitors');
    const statKnownDetectionsEl = document.getElementById('stat-known-detections');
    const statStrangerAlertsEl = document.getElementById('stat-stranger-alerts');
    const statStrangersCard = document.getElementById('stat-strangers-card');
    
    // Users Elements
    const usersListEl = document.getElementById('users-list');
    const openRegisterBtn = document.getElementById('open-register-btn');
    const registerModal = document.getElementById('register-modal');
    const closeModalBtn = document.getElementById('close-modal-btn');
    const cancelRegisterBtn = document.getElementById('cancel-register-btn');
    const registerForm = document.getElementById('register-form');
    
    // Drag & Drop Elements
    const fileDropZone = document.getElementById('file-drop-zone');
    const regImageInput = document.getElementById('reg-image');
    const filePreview = document.getElementById('file-preview');
    
    // Logs Elements
    const logsTbody = document.getElementById('logs-tbody');
    
    // Image Detail Modal Elements
    const imageModal = document.getElementById('image-modal');
    const detailImage = document.getElementById('detail-image');
    const closeImageModal = document.getElementById('close-image-modal');

    // System States
    let lastEventCount = 0;

    // --- Live System Clock ---
    function updateClock() {
        const now = new Date();
        currentTimeEl.innerHTML = `<i class="fa-regular fa-clock"></i> ${now.toISOString().replace('T', ' ').substring(0, 19)} UTC`;
    }
    setInterval(updateClock, 1000);
    updateClock();

    // --- Modal Controllers ---
    openRegisterBtn.addEventListener('click', () => {
        registerModal.classList.add('open');
    });

    const closeRegisterModal = () => {
        registerModal.classList.remove('open');
        registerForm.reset();
        filePreview.style.display = 'none';
        filePreview.innerHTML = '';
    };

    closeModalBtn.addEventListener('click', closeRegisterModal);
    cancelRegisterBtn.addEventListener('click', closeRegisterModal);

    // Close on backdrop click
    registerModal.addEventListener('click', (e) => {
        if (e.target === registerModal) closeRegisterModal();
    });

    // --- Drag & Drop Image Handler ---
    regImageInput.addEventListener('change', (e) => {
        handleFileSelect(e.target.files[0]);
    });

    fileDropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        fileDropZone.style.borderColor = 'var(--primary)';
    });

    fileDropZone.addEventListener('dragleave', () => {
        fileDropZone.style.borderColor = 'var(--border-color)';
    });

    fileDropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        fileDropZone.style.borderColor = 'var(--border-color)';
        if (e.dataTransfer.files.length > 0) {
            regImageInput.files = e.dataTransfer.files;
            handleFileSelect(e.dataTransfer.files[0]);
        }
    });

    function handleFileSelect(file) {
        if (!file || !file.type.match('image.*')) {
            alert('Please select a valid image file (PNG/JPG).');
            return;
        }
        
        const reader = new FileReader();
        reader.onload = (e) => {
            filePreview.innerHTML = `<img src="${e.target.result}" alt="Face Photograph Preview">`;
            filePreview.style.display = 'block';
        };
        reader.readAsDataURL(file);
    }

    // --- Image Detail Lightbox ---
    function showImageLightbox(src, title) {
        detailImage.src = src;
        document.getElementById('image-modal-title').textContent = title || "Captured Face Snapshot";
        imageModal.classList.add('open');
    }

    closeImageModal.addEventListener('click', () => {
        imageModal.classList.remove('open');
    });

    imageModal.addEventListener('click', (e) => {
        if (e.target === imageModal) imageModal.classList.remove('open');
    });

    // --- Form AJAX Submission ---
    registerForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const submitBtn = document.getElementById('submit-register-btn');
        const btnText = submitBtn.querySelector('.btn-text');
        const spinner = submitBtn.querySelector('.spinner');
        
        // Show loading state
        submitBtn.disabled = true;
        btnText.textContent = "Processing ONNX...";
        spinner.classList.remove('hidden');
        
        const formData = new FormData(registerForm);
        
        try {
            const response = await fetch('/api/register', {
                method: 'POST',
                body: formData
            });
            
            const result = await response.json();
            if (result.success) {
                alert(`Face Database rebuilt! ${result.message}`);
                closeRegisterModal();
                fetchUsers();
                fetchStats();
            } else {
                alert(`Failed to register: ${result.message}`);
            }
        } catch (error) {
            console.error('Registration error:', error);
            alert('An error occurred during network submission.');
        } finally {
            // Restore button state
            submitBtn.disabled = false;
            btnText.textContent = "Build & Register";
            spinner.classList.add('hidden');
        }
    });

    // --- API Data Fetching ---

    // 1. Fetch Stats
    async function fetchStats() {
        try {
            const response = await fetch('/api/stats');
            const data = await response.json();
            
            hudFpsEl.textContent = `${data.fps.toFixed(1)} FPS`;
            statTotalVisitorsEl.textContent = data.total_visitors;
            statKnownDetectionsEl.textContent = data.known_detections;
            statStrangerAlertsEl.textContent = data.stranger_alerts;
            
            // Update Hardware Acceleration Device info
            const hudHardwareEl = document.getElementById('hud-hardware');
            if (hudHardwareEl && data.device) {
                hudHardwareEl.textContent = data.device;
                if (data.device.includes('GPU')) {
                    hudHardwareEl.className = "value text-success";
                } else {
                    hudHardwareEl.className = "value";
                }
            }
            
            // Pulse crimson if there are stranger alerts
            if (data.stranger_alerts > 0) {
                statStrangersCard.classList.add('active');
            } else {
                statStrangersCard.classList.remove('active');
            }
        } catch (error) {
            console.error('Error fetching stats:', error);
        }
    }

    // 2. Fetch Users list
    async function fetchUsers() {
        try {
            const response = await fetch('/api/users');
            const users = await response.json();
            
            if (users.length === 0) {
                usersListEl.innerHTML = `<li class="list-placeholder">No registered users</li>`;
                return;
            }
            
            usersListEl.innerHTML = users.map(user => `
                <li class="user-item">
                    <div class="user-info">
                        <div class="user-avatar">${user.name.charAt(0).toUpperCase()}</div>
                        <span class="user-name">${user.name}</span>
                    </div>
                    <span class="img-count">${user.images_count} Photo(s)</span>
                </li>
            `).join('');
        } catch (error) {
            console.error('Error fetching users:', error);
        }
    }

    // 3. Fetch Event Logs
    async function fetchEvents() {
        try {
            const response = await fetch('/api/events?limit=30');
            const events = await response.json();
            
            if (events.length === 0) {
                logsTbody.innerHTML = `
                    <tr>
                        <td colspan="5" class="table-placeholder">Awaiting events from live stream...</td>
                    </tr>
                `;
                return;
            }

            // Check if there are new stranger alerts, flash the card/screen if so
            if (events.length > lastEventCount) {
                const newEvents = events.slice(0, events.length - lastEventCount);
                const hasNewStranger = newEvents.some(e => e.event_type === 'stranger_detected');
                if (hasNewStranger) {
                    flashStrangerAlert();
                }
                lastEventCount = events.length;
            }
            
            logsTbody.innerHTML = events.map(event => {
                const isStranger = event.event_type === 'stranger_detected';
                const badgeClass = isStranger ? 'badge-stranger' : 'badge-known';
                const badgeLabel = isStranger ? 'Stranger Alert' : 'Known Face';
                const formattedTime = event.timestamp.replace('T', ' ').substring(0, 19);
                
                // Snapshot display
                let imageCell = '<span class="text-muted">No Snapshot</span>';
                if (event.snapshot_path) {
                    imageCell = `
                        <div class="thumbnail-wrap" onclick="viewSnapshot('${event.snapshot_path}', 'Track ${event.track_id} - ${event.person_name}')">
                            <img src="${event.snapshot_path}" alt="Captured face">
                        </div>
                    `;
                }
                
                return `
                    <tr class="${isStranger ? 'stranger-row' : ''}">
                        <td class="log-time">${formattedTime}</td>
                        <td class="font-mono">#${event.track_id}</td>
                        <td class="font-mono ${isStranger ? 'text-danger' : 'text-success'}">${event.person_name}</td>
                        <td>
                            <span class="log-badge ${badgeClass}">${badgeLabel}</span>
                        </td>
                        <td>${imageCell}</td>
                    </tr>
                `;
            }).join('');
        } catch (error) {
            console.error('Error fetching event logs:', error);
        }
    }

    // Flash background effect on new stranger alert
    function flashStrangerAlert() {
        // Play alert sound if wanted, or screen flicker
        const borderElement = document.getElementById('stat-strangers-card');
        borderElement.style.animation = 'none';
        setTimeout(() => {
            borderElement.style.animation = 'border-danger-glow 0.5s 4 alternate';
        }, 10);
    }

    // Expose lightbox viewer function to global window context so onclick works
    window.viewSnapshot = function(path, title) {
        showImageLightbox(path, title);
    };

    // --- Initialize & Set Intervals ---
    fetchUsers();
    fetchStats();
    fetchEvents();

    // Set polling timers (avoid thrashing, distribute loads)
    setInterval(fetchStats, 1000);  // HUD updates every second
    setInterval(fetchEvents, 2000); // Event logs check every 2 seconds
    setInterval(fetchUsers, 5000);  // Users database check every 5 seconds
});
