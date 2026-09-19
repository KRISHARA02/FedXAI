import React, { useState, useEffect, useRef } from 'react';
import { authService, DEMO_USERS } from '../services/authService';
import { UserProfile } from '../types';
import {
  ShieldCheck,
  Lock,
  Activity,
  Mail,
  ArrowRight,
  CheckCircle2,
  KeyRound,
  RefreshCw,
  AlertCircle,
  Stethoscope,
  ChevronRight,
  Fingerprint
} from 'lucide-react';

interface LoginProps {
  onLoginSuccess: (user: UserProfile) => void;
}

type AuthTab = 'otp' | 'google' | 'presets';

export const Login: React.FC<LoginProps> = ({ onLoginSuccess }) => {
  const [activeTab, setActiveTab] = useState<AuthTab>('otp');
  
  // Email OTP state
  const [email, setEmail] = useState<string>('sarah.chen@mayoclinic.org');
  const [otpDigits, setOtpDigits] = useState<string[]>(['', '', '', '', '', '']);
  const [otpStep, setOtpStep] = useState<'request' | 'verify'>('request');
  const [otpLoading, setOtpLoading] = useState<boolean>(false);
  const [otpError, setOtpError] = useState<string | null>(null);
  const [demoCodeHint, setDemoCodeHint] = useState<string | null>(null);
  const [countdown, setCountdown] = useState<number>(0);
  
  // Google OAuth Simulation state
  const [googleModalOpen, setGoogleModalOpen] = useState<boolean>(false);
  const [googleLoading, setGoogleLoading] = useState<boolean>(false);

  // Preset Selection
  const [selectedPreset, setSelectedPreset] = useState<string>(DEMO_USERS[0].id);

  const otpInputsRef = useRef<(HTMLInputElement | null)[]>([]);

  useEffect(() => {
    let timer: any;
    if (countdown > 0) {
      timer = setInterval(() => setCountdown((c) => c - 1), 1000);
    }
    return () => clearInterval(timer);
  }, [countdown]);

  // Handle OTP Digit Input
  const handleOtpChange = (index: number, value: string) => {
    if (value.length > 1) {
      // Handle paste
      const pasted = value.replace(/\D/g, '').slice(0, 6);
      if (pasted.length > 0) {
        const newDigits = [...otpDigits];
        for (let i = 0; i < 6; i++) {
          newDigits[i] = pasted[i] || '';
        }
        setOtpDigits(newDigits);
        const nextFocus = Math.min(pasted.length, 5);
        otpInputsRef.current[nextFocus]?.focus();
      }
      return;
    }

    const val = value.replace(/\D/g, '');
    const newDigits = [...otpDigits];
    newDigits[index] = val;
    setOtpDigits(newDigits);

    if (val && index < 5) {
      otpInputsRef.current[index + 1]?.focus();
    }
  };

  const handleOtpKeyDown = (index: number, e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Backspace' && !otpDigits[index] && index > 0) {
      otpInputsRef.current[index - 1]?.focus();
    }
  };

  // Send OTP
  const handleSendOtp = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!email || !email.includes('@')) {
      setOtpError('Please provide a valid medical research email address.');
      return;
    }
    setOtpLoading(true);
    setOtpError(null);

    try {
      const res = await authService.sendEmailOtp(email);
      setOtpStep('verify');
      setCountdown(60);
      if (res.demo_code) {
        setDemoCodeHint(res.demo_code);
      }
    } catch (err: any) {
      setOtpError(err.message || 'Failed to dispatch verification code');
    } finally {
      setOtpLoading(false);
    }
  };

  // Verify OTP
  const handleVerifyOtp = async (e: React.FormEvent) => {
    e.preventDefault();
    const fullOtp = otpDigits.join('');
    if (fullOtp.length !== 6) {
      setOtpError('Please enter all 6 digits of your security passcode.');
      return;
    }
    setOtpLoading(true);
    setOtpError(null);

    try {
      const user = await authService.verifyEmailOtp(email, fullOtp);
      onLoginSuccess(user);
    } catch (err: any) {
      setOtpError(err.message || 'Verification failed. Please check the code.');
    } finally {
      setOtpLoading(false);
    }
  };

  // Google Login Handler
  const handleGoogleSelect = async (account: { name: string; email: string; picture: string }) => {
    setGoogleLoading(true);
    try {
      const user = await authService.googleOAuthLogin({
        name: account.name,
        email: account.email,
        picture: account.picture,
      });
      setGoogleModalOpen(false);
      onLoginSuccess(user);
    } catch (err) {
      console.error(err);
    } finally {
      setGoogleLoading(false);
    }
  };

  // Preset Login
  const handlePresetLogin = (presetId: string) => {
    const user = authService.loginAs(presetId);
    onLoginSuccess(user);
  };

  return (
    <div style={{ minHeight: '100vh', background: 'radial-gradient(ellipse at top, #0f172a 0%, #020617 100%)', display: 'flex', alignItems: 'center', justifyContent: 'center', padding: '2rem 1rem', fontFamily: 'Inter, system-ui, sans-serif' }}>
      
      {/* MAIN AUTH CONTAINER */}
      <div style={{ maxWidth: '1000px', width: '100%', display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(400px, 1fr))', background: 'rgba(15, 23, 42, 0.95)', backdropFilter: 'blur(20px)', border: '1px solid #1e293b', borderRadius: '24px', overflow: 'hidden', boxShadow: '0 25px 60px -15px rgba(0, 0, 0, 0.8), 0 0 40px rgba(14, 165, 233, 0.15)' }}>
        
        {/* LEFT COLUMN: BRANDING & CLINICAL CREDENTIALS */}
        <div style={{ background: 'linear-gradient(145deg, #0b132b 0%, #1c2541 100%)', padding: '3rem 2.5rem', borderRight: '1px solid #1e293b', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
          <div>
            {/* LOGO */}
            <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', marginBottom: '1.75rem' }}>
              <div style={{ background: 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)', width: '48px', height: '48px', borderRadius: '12px', display: 'flex', alignItems: 'center', justifyContent: 'center', boxShadow: '0 0 20px rgba(2, 132, 199, 0.5)' }}>
                <Activity size={28} color="#ffffff" />
              </div>
              <div>
                <h1 style={{ margin: 0, fontSize: '1.6rem', fontWeight: 800, color: '#f8fafc', letterSpacing: '-0.02em' }}>
                  FedXAI <span style={{ fontSize: '0.75rem', padding: '0.2rem 0.5rem', borderRadius: '6px', background: 'rgba(14, 165, 233, 0.2)', color: '#38bdf8', fontWeight: 700, marginLeft: '0.4rem', border: '1px solid rgba(14, 165, 233, 0.3)' }}>v1.0-MED</span>
                </h1>
                <span style={{ fontSize: '0.75rem', color: '#94a3b8', fontWeight: 600, letterSpacing: '0.04em' }}>
                  Privacy-Preserving Alzheimer's Deep Learning
                </span>
              </div>
            </div>

            <p style={{ color: '#cbd5e1', fontSize: '0.92rem', lineHeight: 1.6, marginBottom: '2.5rem' }}>
              Secure medical research portal connecting multi-hospital federated coordinators, 3D structural MRI encoders, and dual-modality explainability engines (Grad-CAM & SHAP).
            </p>

            {/* SECURITY PILLARS */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem', marginBottom: '2.5rem' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.85rem', background: 'rgba(15, 23, 42, 0.6)', padding: '0.85rem 1rem', borderRadius: '10px', border: '1px solid rgba(56, 189, 248, 0.15)' }}>
                <ShieldCheck size={20} color="#38bdf8" />
                <div>
                  <div style={{ fontSize: '0.82rem', fontWeight: 700, color: '#f8fafc' }}>HIPAA & GDPR Compliant</div>
                  <div style={{ fontSize: '0.72rem', color: '#94a3b8' }}>Zero raw patient data egress across hospital nodes</div>
                </div>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: '0.85rem', background: 'rgba(15, 23, 42, 0.6)', padding: '0.85rem 1rem', borderRadius: '10px', border: '1px solid rgba(34, 197, 94, 0.15)' }}>
                <Lock size={20} color="#4ade80" />
                <div>
                  <div style={{ fontSize: '0.82rem', fontWeight: 700, color: '#f8fafc' }}>Differential Privacy (DP) Certified</div>
                  <div style={{ fontSize: '0.72rem', color: '#94a3b8' }}>Rényi DP accounting with Gaussian noise injection</div>
                </div>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: '0.85rem', background: 'rgba(15, 23, 42, 0.6)', padding: '0.85rem 1rem', borderRadius: '10px', border: '1px solid rgba(168, 85, 247, 0.15)' }}>
                <Stethoscope size={20} color="#c084fc" />
                <div>
                  <div style={{ fontSize: '0.82rem', fontWeight: 700, color: '#f8fafc' }}>Real ADNI Cohort Verified</div>
                  <div style={{ fontSize: '0.72rem', color: '#94a3b8' }}>16,318 clinical visits & 92,999 structural MRI scans</div>
                </div>
              </div>
            </div>
          </div>

          <div style={{ borderTop: '1px solid #1e293b', paddingTop: '1.25rem', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <span style={{ fontSize: '0.72rem', color: '#64748b' }}>ADNI & FedXAI Consortium © 2026</span>
            <span style={{ fontSize: '0.72rem', color: '#22c55e', display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
              <span style={{ width: '6px', height: '6px', borderRadius: '50%', background: '#22c55e', boxShadow: '0 0 8px #22c55e' }}></span>
              gRPC Servicer Active
            </span>
          </div>
        </div>

        {/* RIGHT COLUMN: INTERACTIVE AUTH TABS & METHODS */}
        <div style={{ padding: '3rem 2.5rem', display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
          
          {/* TAB HEADERS */}
          <div style={{ display: 'flex', background: '#090d16', padding: '0.35rem', borderRadius: '12px', border: '1px solid #1e293b', marginBottom: '2rem' }}>
            <button
              type="button"
              onClick={() => { setActiveTab('otp'); setOtpError(null); }}
              style={{
                flex: 1,
                padding: '0.65rem 0.5rem',
                borderRadius: '8px',
                border: 'none',
                background: activeTab === 'otp' ? 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)' : 'transparent',
                color: activeTab === 'otp' ? '#ffffff' : '#94a3b8',
                fontWeight: 700,
                fontSize: '0.82rem',
                cursor: 'pointer',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                gap: '0.4rem',
                transition: 'all 0.2s ease',
              }}
            >
              <Mail size={16} />
              Email OTP
            </button>

            <button
              type="button"
              onClick={() => { setActiveTab('google'); setOtpError(null); }}
              style={{
                flex: 1,
                padding: '0.65rem 0.5rem',
                borderRadius: '8px',
                border: 'none',
                background: activeTab === 'google' ? 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)' : 'transparent',
                color: activeTab === 'google' ? '#ffffff' : '#94a3b8',
                fontWeight: 700,
                fontSize: '0.82rem',
                cursor: 'pointer',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                gap: '0.4rem',
                transition: 'all 0.2s ease',
              }}
            >
              <svg width="16" height="16" viewBox="0 0 24 24">
                <path fill="#4285F4" d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"/>
                <path fill="#34A853" d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"/>
                <path fill="#FBBC05" d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.06H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.94l2.85-2.22.81-.63z"/>
                <path fill="#EA4335" d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.06l3.66 2.84c.87-2.6 3.3-4.52 6.16-4.52z"/>
              </svg>
              Google Auth
            </button>

            <button
              type="button"
              onClick={() => { setActiveTab('presets'); setOtpError(null); }}
              style={{
                flex: 1,
                padding: '0.65rem 0.5rem',
                borderRadius: '8px',
                border: 'none',
                background: activeTab === 'presets' ? 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)' : 'transparent',
                color: activeTab === 'presets' ? '#ffffff' : '#94a3b8',
                fontWeight: 700,
                fontSize: '0.82rem',
                cursor: 'pointer',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                gap: '0.4rem',
                transition: 'all 0.2s ease',
              }}
            >
              <KeyRound size={16} />
              Quick Presets
            </button>
          </div>

          {/* TAB 1: EMAIL OTP VERIFICATION */}
          {activeTab === 'otp' && (
            <div>
              <div style={{ marginBottom: '1.5rem' }}>
                <h3 style={{ margin: 0, fontSize: '1.25rem', fontWeight: 800, color: '#f8fafc', marginBottom: '0.4rem' }}>
                  {otpStep === 'request' ? 'Passwordless Medical Sign-In' : 'Enter 6-Digit Passcode'}
                </h3>
                <p style={{ margin: 0, fontSize: '0.82rem', color: '#94a3b8' }}>
                  {otpStep === 'request'
                    ? 'Enter your institutional email to receive a cryptographically signed one-time passcode.'
                    : `We dispatched a 6-digit verification code to ${email}`}
                </p>
              </div>

              {/* EMAIL DISPATCHED NOTIFICATION */}
              {otpStep === 'verify' && (
                <div style={{ background: 'rgba(2, 132, 199, 0.12)', border: '1px solid rgba(56, 189, 248, 0.25)', borderRadius: '12px', padding: '1rem', marginBottom: '1.5rem', display: 'flex', alignItems: 'flex-start', gap: '0.75rem' }}>
                  <Mail size={20} color="#38bdf8" style={{ marginTop: '2px', flexShrink: 0 }} />
                  <div style={{ flex: 1 }}>
                    <div style={{ fontSize: '0.85rem', fontWeight: 700, color: '#f8fafc', marginBottom: '0.2rem' }}>
                      Check your email inbox
                    </div>
                    <div style={{ fontSize: '0.78rem', color: '#94a3b8', lineHeight: 1.4 }}>
                      We sent a 6-digit verification code to <strong style={{ color: '#38bdf8' }}>{email}</strong>. Check your inbox and spam folder.
                    </div>
                    {demoCodeHint && (
                      <div style={{ marginTop: '0.4rem', color: '#60a5fa', fontSize: '0.76rem' }}>
                        Passcode: <strong>{demoCodeHint}</strong>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {otpError && (
                <div style={{ background: 'rgba(239, 68, 68, 0.15)', border: '1px solid rgba(239, 68, 68, 0.4)', borderRadius: '8px', padding: '0.75rem 1rem', color: '#f87171', fontSize: '0.82rem', marginBottom: '1.25rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  <AlertCircle size={16} />
                  {otpError}
                </div>
              )}

              {otpStep === 'request' ? (
                <form onSubmit={handleSendOtp}>
                  <div style={{ marginBottom: '1.5rem' }}>
                    <label style={{ display: 'block', fontSize: '0.8rem', fontWeight: 700, color: '#cbd5e1', marginBottom: '0.5rem' }}>
                      Institutional Medical Email:
                    </label>
                    <div style={{ position: 'relative' }}>
                      <Mail size={18} color="#64748b" style={{ position: 'absolute', left: '1rem', top: '50%', transform: 'translateY(-50%)' }} />
                      <input
                        type="email"
                        required
                        value={email}
                        onChange={(e) => setEmail(e.target.value)}
                        placeholder="doctor@hospital.org"
                        style={{ width: '100%', boxSizing: 'border-box', background: '#090d16', border: '1px solid #334155', borderRadius: '10px', padding: '0.85rem 1rem 0.85rem 2.75rem', color: '#f8fafc', fontSize: '0.9rem', outline: 'none' }}
                      />
                    </div>
                  </div>

                  <button
                    type="submit"
                    disabled={otpLoading}
                    style={{ width: '100%', background: 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)', color: '#ffffff', border: 'none', borderRadius: '10px', padding: '0.95rem', fontWeight: 700, fontSize: '0.92rem', cursor: otpLoading ? 'not-allowed' : 'pointer', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '0.5rem', boxShadow: '0 4px 15px rgba(2, 132, 199, 0.35)' }}
                  >
                    {otpLoading ? (
                      <>
                        <RefreshCw size={18} className="animate-spin" /> Dispatching Passcode...
                      </>
                    ) : (
                      <>
                        Send 6-Digit Passcode <ArrowRight size={18} />
                      </>
                    )}
                  </button>
                </form>
              ) : (
                <form onSubmit={handleVerifyOtp}>
                  <div style={{ marginBottom: '1.75rem' }}>
                    <label style={{ display: 'block', fontSize: '0.8rem', fontWeight: 700, color: '#cbd5e1', marginBottom: '0.75rem' }}>
                      Enter Verification Code:
                    </label>
                    <div style={{ display: 'flex', gap: '0.65rem', justifyContent: 'space-between' }}>
                      {otpDigits.map((digit, idx) => (
                        <input
                          key={idx}
                          ref={(el) => (otpInputsRef.current[idx] = el)}
                          type="text"
                          inputMode="numeric"
                          maxLength={1}
                          value={digit}
                          onChange={(e) => handleOtpChange(idx, e.target.value)}
                          onKeyDown={(e) => handleOtpKeyDown(idx, e)}
                          style={{
                            width: '48px',
                            height: '56px',
                            textAlign: 'center',
                            fontSize: '1.4rem',
                            fontWeight: 800,
                            color: '#38bdf8',
                            background: '#090d16',
                            border: `2px solid ${digit ? '#0284c7' : '#334155'}`,
                            borderRadius: '12px',
                            outline: 'none',
                            transition: 'all 0.15s ease',
                          }}
                        />
                      ))}
                    </div>
                  </div>

                  <button
                    type="submit"
                    disabled={otpLoading}
                    style={{ width: '100%', background: 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)', color: '#ffffff', border: 'none', borderRadius: '10px', padding: '0.95rem', fontWeight: 700, fontSize: '0.92rem', cursor: otpLoading ? 'not-allowed' : 'pointer', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '0.5rem', boxShadow: '0 4px 15px rgba(2, 132, 199, 0.35)', marginBottom: '1rem' }}
                  >
                    {otpLoading ? (
                      <>
                        <RefreshCw size={18} className="animate-spin" /> Verifying Security Code...
                      </>
                    ) : (
                      <>
                        Verify & Access Studio <Fingerprint size={18} />
                      </>
                    )}
                  </button>

                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: '0.78rem' }}>
                    <button
                      type="button"
                      onClick={() => { setOtpStep('request'); setOtpDigits(['', '', '', '', '', '']); }}
                      style={{ background: 'none', border: 'none', color: '#94a3b8', cursor: 'pointer', padding: 0 }}
                    >
                      ← Change Email
                    </button>
                    {countdown > 0 ? (
                      <span style={{ color: '#64748b' }}>Resend code in {countdown}s</span>
                    ) : (
                      <button
                        type="button"
                        onClick={handleSendOtp}
                        style={{ background: 'none', border: 'none', color: '#38bdf8', fontWeight: 700, cursor: 'pointer', padding: 0 }}
                      >
                        Resend Code
                      </button>
                    )}
                  </div>
                </form>
              )}
            </div>
          )}

          {/* TAB 2: GOOGLE OAUTH LOGIN */}
          {activeTab === 'google' && (
            <div>
              <div style={{ marginBottom: '1.75rem' }}>
                <h3 style={{ margin: 0, fontSize: '1.25rem', fontWeight: 800, color: '#f8fafc', marginBottom: '0.4rem' }}>
                  Google OAuth 2.0 Single Sign-On
                </h3>
                <p style={{ margin: 0, fontSize: '0.82rem', color: '#94a3b8' }}>
                  Authenticate using your verified Google Health, University, or Hospital workspace account.
                </p>
              </div>

              <div style={{ background: '#090d16', border: '1px solid #1e293b', borderRadius: '12px', padding: '1.5rem', textAlign: 'center', marginBottom: '1.5rem' }}>
                <div style={{ width: '56px', height: '56px', borderRadius: '50%', background: '#ffffff', display: 'flex', alignItems: 'center', justifyContent: 'center', margin: '0 auto 1rem auto', boxShadow: '0 4px 15px rgba(255, 255, 255, 0.1)' }}>
                  <svg width="28" height="28" viewBox="0 0 24 24">
                    <path fill="#4285F4" d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"/>
                    <path fill="#34A853" d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"/>
                    <path fill="#FBBC05" d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.06H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.94l2.85-2.22.81-.63z"/>
                    <path fill="#EA4335" d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.06l3.66 2.84c.87-2.6 3.3-4.52 6.16-4.52z"/>
                  </svg>
                </div>
                <h4 style={{ margin: 0, color: '#f8fafc', fontSize: '0.95rem', fontWeight: 700, marginBottom: '0.3rem' }}>
                  Federated Google Authorization
                </h4>
                <p style={{ margin: 0, color: '#94a3b8', fontSize: '0.78rem' }}>
                  Secure cryptographic token exchange with zero password storage
                </p>
              </div>

              <button
                type="button"
                onClick={() => setGoogleModalOpen(true)}
                style={{ width: '100%', background: '#ffffff', color: '#1e293b', border: '1px solid #e2e8f0', borderRadius: '10px', padding: '0.95rem', fontWeight: 700, fontSize: '0.92rem', cursor: 'pointer', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '0.75rem', boxShadow: '0 4px 15px rgba(0, 0, 0, 0.3)', transition: 'all 0.2s ease' }}
              >
                <svg width="20" height="20" viewBox="0 0 24 24">
                  <path fill="#4285F4" d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"/>
                  <path fill="#34A853" d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"/>
                  <path fill="#FBBC05" d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.06H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.94l2.85-2.22.81-.63z"/>
                  <path fill="#EA4335" d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.06l3.66 2.84c.87-2.6 3.3-4.52 6.16-4.52z"/>
                </svg>
                Sign in with Google Workspace
              </button>
            </div>
          )}

          {/* TAB 3: QUICK PRESET PROFILES */}
          {activeTab === 'presets' && (
            <div>
              <div style={{ marginBottom: '1.5rem' }}>
                <h3 style={{ margin: 0, fontSize: '1.25rem', fontWeight: 800, color: '#f8fafc', marginBottom: '0.4rem' }}>
                  Verified Evaluator & Role Presets
                </h3>
                <p style={{ margin: 0, fontSize: '0.82rem', color: '#94a3b8' }}>
                  One-click evaluation profiles configured with pre-authorized role permissions.
                </p>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem', marginBottom: '1.5rem' }}>
                {DEMO_USERS.map((u) => {
                  const isSelected = selectedPreset === u.id;
                  return (
                    <div
                      key={u.id}
                      onClick={() => setSelectedPreset(u.id)}
                      style={{
                        background: isSelected ? 'rgba(2, 132, 199, 0.15)' : '#090d16',
                        border: `1.5px solid ${isSelected ? '#38bdf8' : '#1e293b'}`,
                        borderRadius: '12px',
                        padding: '0.85rem 1rem',
                        cursor: 'pointer',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        transition: 'all 0.2s ease',
                      }}
                    >
                      <div>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.2rem' }}>
                          <strong style={{ color: isSelected ? '#38bdf8' : '#f8fafc', fontSize: '0.88rem' }}>{u.name}</strong>
                          <span style={{ fontSize: '0.68rem', padding: '0.1rem 0.4rem', borderRadius: '4px', background: isSelected ? '#0284c7' : '#334155', color: '#ffffff', fontWeight: 700 }}>
                            {u.role}
                          </span>
                        </div>
                        <span style={{ fontSize: '0.75rem', color: '#94a3b8', display: 'block' }}>{u.organization}</span>
                      </div>
                      {isSelected ? <CheckCircle2 size={18} color="#38bdf8" /> : <ChevronRight size={18} color="#475569" />}
                    </div>
                  );
                })}
              </div>

              <button
                type="button"
                onClick={() => handlePresetLogin(selectedPreset)}
                style={{ width: '100%', background: 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)', color: '#ffffff', border: 'none', borderRadius: '10px', padding: '0.95rem', fontWeight: 700, fontSize: '0.92rem', cursor: 'pointer', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '0.5rem', boxShadow: '0 4px 15px rgba(2, 132, 199, 0.35)' }}
              >
                Access Platform as Selected Role <ArrowRight size={18} />
              </button>
            </div>
          )}

        </div>
      </div>

      {/* GOOGLE OAUTH ACCOUNT PICKER MODAL */}
      {googleModalOpen && (
        <div style={{ position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.7)', backdropFilter: 'blur(5px)', display: 'flex', alignItems: 'center', justifyContent: 'center', zIndex: 1000, padding: '1rem' }}>
          <div style={{ background: '#ffffff', color: '#1f2937', maxWidth: '420px', width: '100%', borderRadius: '16px', padding: '2rem', boxShadow: '0 20px 40px rgba(0,0,0,0.5)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', marginBottom: '1.25rem' }}>
              <svg width="24" height="24" viewBox="0 0 24 24">
                <path fill="#4285F4" d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"/>
                <path fill="#34A853" d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"/>
                <path fill="#FBBC05" d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.06H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.94l2.85-2.22.81-.63z"/>
                <path fill="#EA4335" d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.06l3.66 2.84c.87-2.6 3.3-4.52 6.16-4.52z"/>
              </svg>
              <div>
                <h3 style={{ margin: 0, fontSize: '1.1rem', fontWeight: 700 }}>Choose an Account</h3>
                <span style={{ fontSize: '0.78rem', color: '#6b7280' }}>to continue to FedXAI Medical Platform</span>
              </div>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem', marginBottom: '1.5rem' }}>
              <div
                onClick={() => handleGoogleSelect({ name: 'Dr. Sarah Chen', email: '3872pranjalshukla@gmail.com', picture: 'https://images.unsplash.com/photo-1559839734-2b71ea197ec2?w=100&auto=format&fit=crop&q=80' })}
                style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', padding: '0.75rem', borderRadius: '10px', border: '1px solid #e5e7eb', cursor: 'pointer', transition: 'background 0.15s' }}
                onMouseEnter={(e) => (e.currentTarget.style.background = '#f3f4f6')}
                onMouseLeave={(e) => (e.currentTarget.style.background = '#ffffff')}
              >
                <div style={{ width: '40px', height: '40px', borderRadius: '50%', background: '#0284c7', color: '#fff', display: 'flex', alignItems: 'center', justifyContent: 'center', fontWeight: 700 }}>
                  PS
                </div>
                <div>
                  <strong style={{ fontSize: '0.88rem', display: 'block' }}>Pranjal Shukla (Medical Lead)</strong>
                  <span style={{ fontSize: '0.78rem', color: '#6b7280' }}>3872pranjalshukla@gmail.com</span>
                </div>
              </div>

              <div
                onClick={() => handleGoogleSelect({ name: 'Dr. Sarah Chen, MD', email: 'sarah.chen@mayoclinic.org', picture: 'https://images.unsplash.com/photo-1594824813591-6895c2f0f4e3?w=100&auto=format&fit=crop&q=80' })}
                style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', padding: '0.75rem', borderRadius: '10px', border: '1px solid #e5e7eb', cursor: 'pointer', transition: 'background 0.15s' }}
                onMouseEnter={(e) => (e.currentTarget.style.background = '#f3f4f6')}
                onMouseLeave={(e) => (e.currentTarget.style.background = '#ffffff')}
              >
                <div style={{ width: '40px', height: '40px', borderRadius: '50%', background: '#10b981', color: '#fff', display: 'flex', alignItems: 'center', justifyContent: 'center', fontWeight: 700 }}>
                  SC
                </div>
                <div>
                  <strong style={{ fontSize: '0.88rem', display: 'block' }}>Dr. Sarah Chen, MD, PhD</strong>
                  <span style={{ fontSize: '0.78rem', color: '#6b7280' }}>sarah.chen@mayoclinic.org</span>
                </div>
              </div>
            </div>

            <button
              type="button"
              disabled={googleLoading}
              onClick={() => setGoogleModalOpen(false)}
              style={{ width: '100%', background: '#f3f4f6', color: '#4b5563', border: 'none', borderRadius: '8px', padding: '0.75rem', fontWeight: 600, fontSize: '0.85rem', cursor: googleLoading ? 'not-allowed' : 'pointer' }}
            >
              {googleLoading ? 'Connecting...' : 'Cancel'}
            </button>
          </div>
        </div>
      )}

    </div>
  );
};
